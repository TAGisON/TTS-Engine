// Package server — WebSocket + convertAndSend handlers (SoC from server.go).
package server

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/websocket"
	"github.com/tts-engine/tts-engine/internal/audio"
	"github.com/tts-engine/tts-engine/internal/telephony"
	"github.com/tts-engine/tts-engine/internal/tts"
)

var upgrader = websocket.Upgrader{
	ReadBufferSize:  1024,
	WriteBufferSize: 65536,
	CheckOrigin: func(r *http.Request) bool {
		return true // tighten for production
	},
}

// ---------- WebSocket types ----------

// WSRequest is a WebSocket synthesis request.
type WSRequest struct {
	Type          string             `json:"type"`
	RequestID     string             `json:"request_id"`
	Text          string             `json:"text"`
	Language      string             `json:"language"`
	VoiceID       string             `json:"voice_id"`
	CustomVoiceID string             `json:"custom_voice_id"`
	SampleRate    int                `json:"sample_rate"`
	Format        string             `json:"output_format"`
	Streaming     bool               `json:"streaming"`
	Emotion       *SynthesizeEmotion `json:"emotion"`
	RTP           *WSRTPConfig       `json:"rtp"`
}

// WSRTPConfig is RTP configuration in WebSocket request.
type WSRTPConfig struct {
	Enabled    bool   `json:"enabled"`
	TargetAddr string `json:"target_addr"`
}

// WSResponse is a WebSocket response message.
type WSResponse struct {
	Type       string `json:"type"`
	RequestID  string `json:"request_id"`
	SeqNum     int    `json:"seq_num,omitempty"`
	SampleRate int    `json:"sample_rate,omitempty"`
	IsFinal    bool   `json:"is_final,omitempty"`
	Error      string `json:"error,omitempty"`
	Code       string `json:"code,omitempty"`
}

// ---------- Main WS handler ----------

func (s *Server) handleWebSocket(w http.ResponseWriter, r *http.Request) {
	conn, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		s.logger.Error("websocket upgrade failed", "error", err)
		return
	}
	defer conn.Close()

	s.logger.Info("websocket client connected", "remote", r.RemoteAddr)
	s.metrics.IncrementWSConnections()
	defer s.metrics.DecrementWSConnections()

	for {
		_, message, err := conn.ReadMessage()
		if err != nil {
			if websocket.IsUnexpectedCloseError(err, websocket.CloseGoingAway, websocket.CloseNormalClosure) {
				s.logger.Warn("websocket read error", "error", err)
			}
			return
		}

		var req WSRequest
		if err := json.Unmarshal(message, &req); err != nil {
			s.sendWSError(conn, "", "invalid_request", "invalid JSON: "+err.Error())
			continue
		}

		if req.RequestID == "" {
			req.RequestID = uuid.New().String()
		}

		switch req.Type {
		case "synthesize":
			go s.handleWSSynthesize(conn, &req)
		case "status":
			s.sendWSStatus(conn)
		default:
			s.sendWSError(conn, req.RequestID, "invalid_request", "unknown message type: "+req.Type)
		}
	}
}

// ---------- TestCall WS ----------

func (s *Server) handleWebSocketTestCall(w http.ResponseWriter, r *http.Request) {
	conn, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		s.logger.Error("websocket testCall upgrade failed", "error", err)
		return
	}

	s.logger.Info("websocket testCall client connected", "remote", r.RemoteAddr)

	s.testCallMu.Lock()
	s.testCallConns[conn] = true
	s.testCallMu.Unlock()

	for {
		_, _, err := conn.ReadMessage()
		if err != nil {
			break
		}
	}

	s.testCallMu.Lock()
	delete(s.testCallConns, conn)
	s.testCallMu.Unlock()

	conn.Close()
	s.logger.Info("websocket testCall client disconnected", "remote", r.RemoteAddr)
}

// ---------- Training WS ----------

func (s *Server) handleWebSocketTraining(w http.ResponseWriter, r *http.Request) {
	conn, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		s.logger.Error("websocket training upgrade failed", "error", err)
		return
	}

	s.logger.Info("websocket training client connected", "remote", r.RemoteAddr)

	s.trainingMu.Lock()
	s.trainingConns[conn] = true
	s.trainingMu.Unlock()

	for {
		_, _, err := conn.ReadMessage()
		if err != nil {
			break
		}
	}

	s.trainingMu.Lock()
	delete(s.trainingConns, conn)
	s.trainingMu.Unlock()

	conn.Close()
	s.logger.Info("websocket training client disconnected", "remote", r.RemoteAddr)
}

// ---------- Streaming synthesis ----------

func (s *Server) handleWSSynthesize(conn *websocket.Conn, req *WSRequest) {
	start := time.Now()
	logger := s.logger.WithRequestID(req.RequestID)

	if req.Text == "" {
		s.sendWSError(conn, req.RequestID, "invalid_request", "text is required")
		return
	}

	if req.Language == "" {
		req.Language = s.cfg.TTS.DefaultLanguage
	}
	if req.SampleRate == 0 {
		req.SampleRate = s.cfg.Audio.DefaultSampleRate
	}

	ttsReq := &tts.SynthesisRequest{
		Text:          req.Text,
		Language:      req.Language,
		VoiceID:       req.VoiceID,
		CustomVoiceID: req.CustomVoiceID,
		SampleRate:    req.SampleRate,
		Streaming:     true,
		RequestID:     req.RequestID,
	}

	if req.Emotion != nil {
		ttsReq.Emotion = tts.EmotionParams{
			Label:  req.Emotion.Label,
			Pitch:  req.Emotion.Pitch,
			Speed:  req.Emotion.Speed,
			Energy: req.Emotion.Energy,
		}
	}

	var rtpFramer *telephony.RTPFramer
	var rtpSender *telephony.PacingSender

	if req.RTP != nil && req.RTP.Enabled {
		rtpFramer = telephony.NewRTPFramer(0)
		sender, err := telephony.NewPacingSender(req.RTP.TargetAddr, rtpFramer, s.logger)
		if err != nil {
			logger.Warn("RTP sender creation failed", "error", err)
		} else {
			rtpSender = sender
			defer rtpSender.Close()
		}
	}

	seqNum := 0
	wsMu := &sync.Mutex{}

	err := s.engine.SynthesizeWithStreaming(ttsReq, func(chunk audio.AudioChunk) error {
		wsMu.Lock()
		defer wsMu.Unlock()

		var wavBuf bytes.Buffer
		if err := audio.WriteWAVFile(&wavBuf, chunk.Samples, chunk.SampleRate); err != nil {
			return fmt.Errorf("wav encode: %w", err)
		}

		header := WSResponse{
			Type:       "audio_chunk",
			RequestID:  req.RequestID,
			SeqNum:     seqNum,
			SampleRate: chunk.SampleRate,
			IsFinal:    chunk.Final,
		}
		headerBytes, _ := json.Marshal(header)

		if err := conn.WriteMessage(websocket.TextMessage, headerBytes); err != nil {
			return fmt.Errorf("ws write header: %w", err)
		}
		if err := conn.WriteMessage(websocket.BinaryMessage, wavBuf.Bytes()); err != nil {
			return fmt.Errorf("ws write audio: %w", err)
		}

		if rtpFramer != nil && rtpSender != nil {
			packets := rtpFramer.FrameAudio(chunk.Samples, chunk.SampleRate)
			go rtpSender.SendPackets(packets)
		}

		seqNum++
		return nil
	})

	latency := time.Since(start)
	s.metrics.RecordSynthesisLatency(latency)
	s.metrics.IncrementRequestCount("websocket", "synthesize")

	if err != nil {
		logger.Error("streaming synthesis failed", "error", err)
		s.handleWSSynthesizeFallback(conn, req, start)
		return
	}

	wsMu.Lock()
	comp := map[string]interface{}{
		"type":       "synthesis_complete",
		"request_id": req.RequestID,
		"chunks":     seqNum,
		"latency_ms": latency.Milliseconds(),
	}
	compBytes, _ := json.Marshal(comp)
	conn.WriteMessage(websocket.TextMessage, compBytes)
	wsMu.Unlock()

	logger.Info("streaming synthesis complete", "latency_ms", latency.Milliseconds(), "chunks", seqNum)
}

func (s *Server) handleWSSynthesizeFallback(conn *websocket.Conn, req *WSRequest, start time.Time) {
	s.logger.Infow("ws_synthesize_fallback",
		"request_id", req.RequestID,
		"text_len", len(req.Text),
		"language", req.Language,
	)
	ttsReq := &tts.SynthesisRequest{
		Text:          req.Text,
		Language:      req.Language,
		VoiceID:       req.VoiceID,
		CustomVoiceID: req.CustomVoiceID,
		SampleRate:    req.SampleRate,
		Streaming:     false,
		RequestID:     req.RequestID,
	}
	if req.Emotion != nil {
		ttsReq.Emotion = tts.EmotionParams{
			Label:  req.Emotion.Label,
			Pitch:  req.Emotion.Pitch,
			Speed:  req.Emotion.Speed,
			Energy: req.Emotion.Energy,
		}
	}

	result, err := s.engine.Synthesize(ttsReq)
	if err != nil {
		s.sendWSError(conn, req.RequestID, "internal_error", err.Error())
		return
	}

	var wavBuf bytes.Buffer
	audio.WriteWAVFile(&wavBuf, result.Samples, result.SampleRate)

	header := WSResponse{
		Type:       "audio_chunk",
		RequestID:  req.RequestID,
		SeqNum:     0,
		SampleRate: result.SampleRate,
		IsFinal:    true,
	}
	headerBytes, _ := json.Marshal(header)
	conn.WriteMessage(websocket.TextMessage, headerBytes)
	conn.WriteMessage(websocket.BinaryMessage, wavBuf.Bytes())

	latency := time.Since(start)
	comp := map[string]interface{}{
		"type":       "synthesis_complete",
		"request_id": req.RequestID,
		"chunks":     1,
		"latency_ms": latency.Milliseconds(),
		"fallback":   true,
	}
	compBytes, _ := json.Marshal(comp)
	conn.WriteMessage(websocket.TextMessage, compBytes)
}

// ---------- convertAndSend ----------

func (s *Server) handleConvertAndSend(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	s.logger.Infow("convert_and_send_request",
		"request_id", r.Header.Get("X-Request-ID"),
		"remote_addr", r.RemoteAddr,
	)

	var req struct {
		CallID        string                 `json:"callId"`
		Text          string                 `json:"text"`
		Language      string                 `json:"language"`
		OutputFormat  string                 `json:"output_format"`
		SampleRate    int                    `json:"sample_rate"`
		VoiceID       string                 `json:"voice_id"`
		Emotion       map[string]interface{} `json:"emotion"`
		CustomVoiceID string                 `json:"custom_voice_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"invalid request: %s"}`, err.Error()), http.StatusBadRequest)
		return
	}

	if req.CallID == "" {
		http.Error(w, `{"error":"callId is required"}`, http.StatusBadRequest)
		return
	}
	if req.Text == "" {
		http.Error(w, `{"error":"text is required"}`, http.StatusBadRequest)
		return
	}
	if req.Language == "" {
		req.Language = "en"
	}
	if req.SampleRate == 0 {
		req.SampleRate = 22050
	}

	ttsReq := &tts.SynthesisRequest{
		Text:          req.Text,
		Language:      req.Language,
		VoiceID:       req.VoiceID,
		CustomVoiceID: req.CustomVoiceID,
		SampleRate:    req.SampleRate,
		OutputFormat:  req.OutputFormat,
		RequestID:     uuid.New().String(),
	}

	if req.Emotion != nil {
		label, _ := req.Emotion["label"].(string)
		pitch, _ := req.Emotion["pitch"].(float64)
		speed, _ := req.Emotion["speed"].(float64)
		energy, _ := req.Emotion["energy"].(float64)
		ttsReq.Emotion = tts.EmotionParams{
			Label:  label,
			Pitch:  float32(pitch),
			Speed:  float32(speed),
			Energy: float32(energy),
		}
	}

	go func() {
		var seqNum uint32
		err := s.engine.SynthesizeWithStreaming(ttsReq, func(chunk audio.AudioChunk) error {
			chunkSize := chunk.SampleRate * 5 / 1000 // 5ms chunks
			if chunkSize == 0 {
				chunkSize = 110
			}

			totalSamples := len(chunk.Samples)
			for offset := 0; offset < totalSamples; offset += chunkSize {
				end := offset + chunkSize
				if end > totalSamples {
					end = totalSamples
				}

				subSamples := chunk.Samples[offset:end]

				audioData := make([]byte, len(subSamples)*2)
				for i, sample := range subSamples {
					clamped := float32(math.Max(float64(-1.0), math.Min(float64(1.0), float64(sample))))
					int16Sample := int16(clamped * 32767.0)
					binary.LittleEndian.PutUint16(audioData[i*2:], uint16(int16Sample))
				}

				wsMessage := map[string]interface{}{
					"type":       "audio_chunk",
					"callId":     req.CallID,
					"seqNum":     int(seqNum),
					"sampleRate": chunk.SampleRate,
					"isFinal":    chunk.Final && (offset+chunkSize >= totalSamples),
					"timestamp":  time.Now().UnixNano(),
					"audioData":  base64.StdEncoding.EncodeToString(audioData),
				}

				s.testCallMu.RLock()
				for conn := range s.testCallConns {
					jsonBytes, _ := json.Marshal(wsMessage)
					conn.WriteMessage(websocket.TextMessage, jsonBytes)
				}
				s.testCallMu.RUnlock()

				seqNum++
			}
			return nil
		})

		if err != nil {
			s.logger.Error("convertAndSend synthesis failed", "callId", req.CallID, "error", err)
		} else {
			s.logger.Info("convertAndSend synthesis complete", "callId", req.CallID)
		}
	}()

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status": "streaming",
		"callId": req.CallID,
	})
}

// ---------- WS helpers ----------

func (s *Server) sendWSError(conn *websocket.Conn, requestID, code, message string) {
	s.logger.Warnw("ws_error_sent",
		"request_id", requestID,
		"code", code,
		"message", message,
		"remote_addr", conn.RemoteAddr().String(),
	)
	resp := WSResponse{
		Type:      "error",
		RequestID: requestID,
		Error:     message,
		Code:      code,
	}
	data, _ := json.Marshal(resp)
	conn.WriteMessage(websocket.TextMessage, data)
}

func (s *Server) sendWSStatus(conn *websocket.Conn) {
	resp := map[string]interface{}{
		"type":           "status",
		"status":         "healthy",
		"version":        "0.2.0",
		"models_loaded":  s.engine.ModelCount(),
		"uptime_seconds": int(time.Since(s.startTime).Seconds()),
	}
	data, _ := json.Marshal(resp)
	conn.WriteMessage(websocket.TextMessage, data)
}
