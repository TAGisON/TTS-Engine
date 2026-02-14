// Package server provides the main server that multiplexes gRPC, WebSocket, and HTTP.
package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/websocket"
	"github.com/tts-engine/tts-engine/internal/audio"
	"github.com/tts-engine/tts-engine/internal/config"
	"github.com/tts-engine/tts-engine/internal/logging"
	"github.com/tts-engine/tts-engine/internal/metrics"
	"github.com/tts-engine/tts-engine/internal/telephony"
	"github.com/tts-engine/tts-engine/internal/tts"
)

// Server is the main TTS-Engine server.
type Server struct {
	cfg     *config.Config
	engine  *tts.Engine
	logger  *logging.Logger
	metrics *metrics.Metrics

	// Servers
	httpServer *http.Server
	wsServer   *http.Server
	grpcLn     net.Listener

	// State
	startTime time.Time
	wg        sync.WaitGroup

	// TestCall WebSocket connections for broadcasting
	testCallConns map[*websocket.Conn]bool
	testCallMu    sync.RWMutex
}

// New creates a new server instance.
func New(cfg *config.Config, engine *tts.Engine, logger *logging.Logger, m *metrics.Metrics) (*Server, error) {
	s := &Server{
		cfg:            cfg,
		engine:         engine,
		logger:         logger.WithComponent("server"),
		metrics:        m,
		startTime:      time.Now(),
		testCallConns:  make(map[*websocket.Conn]bool),
	}

	return s, nil
}

// Start begins listening on all configured endpoints.
func (s *Server) Start(ctx context.Context) error {
	s.logger.Info("starting servers",
		"grpc", s.cfg.Server.GRPCAddr,
		"websocket", s.cfg.Server.WebSocketAddr,
		"http", s.cfg.Server.HTTPAddr,
	)

	// Start metrics server
	if s.cfg.Metrics.Enabled {
		s.wg.Add(1)
		go func() {
			defer s.wg.Done()
			s.metrics.Serve(s.cfg.Metrics.Addr, s.cfg.Metrics.Path)
		}()
	}

	// Start HTTP/REST server
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		if err := s.startHTTPServer(); err != nil && err != http.ErrServerClosed {
			s.logger.Error("HTTP server error", "error", err)
		}
	}()

	// Start WebSocket server
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		if err := s.startWebSocketServer(); err != nil && err != http.ErrServerClosed {
			s.logger.Error("WebSocket server error", "error", err)
		}
	}()

	// Start gRPC server
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		if err := s.startGRPCServer(); err != nil {
			s.logger.Error("gRPC server error", "error", err)
		}
	}()

	return nil
}

// Shutdown gracefully stops all servers.
func (s *Server) Shutdown(ctx context.Context) error {
	s.logger.Info("shutting down servers")

	var errs []error

	if s.httpServer != nil {
		if err := s.httpServer.Shutdown(ctx); err != nil {
			errs = append(errs, fmt.Errorf("http shutdown: %w", err))
		}
	}

	if s.wsServer != nil {
		if err := s.wsServer.Shutdown(ctx); err != nil {
			errs = append(errs, fmt.Errorf("ws shutdown: %w", err))
		}
	}

	if s.grpcLn != nil {
		s.grpcLn.Close()
	}

	s.wg.Wait()

	if len(errs) > 0 {
		return fmt.Errorf("shutdown errors: %v", errs)
	}
	return nil
}

// ============ HTTP/REST Server ============

func (s *Server) startHTTPServer() error {
	mux := http.NewServeMux()

	// Health check (no auth) — aliased for K8s probes
	mux.HandleFunc("/v1/health", s.handleHealth)
	mux.HandleFunc("/health", s.handleHealth)

	// Status
	mux.HandleFunc("/v1/status", s.authMiddleware(s.handleStatus))

	// Synthesize (file output)
	mux.HandleFunc("/v1/synthesize", s.authMiddleware(s.handleSynthesize))

	// Voice management
	mux.HandleFunc("/v1/voices", s.authMiddleware(s.handleVoices))

	// Emotion presets
	mux.HandleFunc("/v1/emotions", s.authMiddleware(s.handleEmotions))

	// Custom voice profiles
	mux.HandleFunc("/v1/voices/custom", s.authMiddleware(s.handleCustomVoices))
	mux.HandleFunc("/v1/voices/custom/upload", s.authMiddleware(s.handleCustomVoiceUpload))
	mux.HandleFunc("/v1/voices/custom/train", s.authMiddleware(s.handleCustomVoiceTrain))
	mux.HandleFunc("/v1/voices/custom/delete", s.authMiddleware(s.handleCustomVoiceDelete))
	mux.HandleFunc("/v1/voices/custom/test", s.authMiddleware(s.handleCustomVoiceTest))

	// Serve uploaded audio files for playback
	mux.HandleFunc("/v1/voices/custom/audio/", s.handleCustomVoiceAudio)

	mux.HandleFunc("/v1/convertAndSend/", s.authMiddleware(s.handleConvertAndSend))

	// Debug UI — serve static files (no auth for local development)
	mux.HandleFunc("/", s.handleDebugUI)
	mux.HandleFunc("/ui", s.handleDebugUI)

	s.httpServer = &http.Server{
		Addr:         s.cfg.Server.HTTPAddr,
		Handler:      s.requestIDMiddleware(mux),
		ReadTimeout:  s.cfg.Server.ReadTimeout,
		WriteTimeout: s.cfg.Server.WriteTimeout,
	}

	s.logger.Info("HTTP server listening", "addr", s.cfg.Server.HTTPAddr)
	return s.httpServer.ListenAndServe()
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":  "healthy",
		"version": "0.1.0",
	})
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	var memStats runtime.MemStats
	runtime.ReadMemStats(&memStats)

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":         "healthy",
		"version":        "0.1.0",
		"models_loaded":  s.engine.ModelCount(),
		"uptime_seconds": int(time.Since(s.startTime).Seconds()),
		"resources": map[string]interface{}{
			"memory_mb":  memStats.Alloc / 1024 / 1024,
			"goroutines": runtime.NumGoroutine(),
			"num_cpu":    runtime.NumCPU(),
		},
	})
}

// SynthesizeHTTPRequest is the REST API request body.
type SynthesizeHTTPRequest struct {
	Text          string             `json:"text"`
	Language      string             `json:"language"`
	VoiceID       string             `json:"voice_id"`
	CustomVoiceID string             `json:"custom_voice_id"`
	SampleRate    int                `json:"sample_rate"`
	OutputFormat  string             `json:"output_format"`
	Emotion       *SynthesizeEmotion `json:"emotion"`
}

// SynthesizeEmotion contains emotion parameters.
type SynthesizeEmotion struct {
	Label  string  `json:"label"`
	Pitch  float32 `json:"pitch"`
	Speed  float32 `json:"speed"`
	Energy float32 `json:"energy"`
}

func (s *Server) handleSynthesize(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	start := time.Now()
	requestID := r.Header.Get("X-Request-ID")
	if requestID == "" {
		requestID = uuid.New().String()
	}

	var req SynthesizeHTTPRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"invalid request: %s"}`, err), http.StatusBadRequest)
		return
	}

	if req.Text == "" {
		http.Error(w, `{"error":"text is required"}`, http.StatusBadRequest)
		return
	}

	if req.Language == "" {
		req.Language = s.cfg.TTS.DefaultLanguage
	}
	if req.SampleRate == 0 {
		req.SampleRate = s.cfg.Audio.DefaultSampleRate
	}
	if req.OutputFormat == "" {
		req.OutputFormat = "wav"
	}

	// Build TTS request
	ttsReq := &tts.SynthesisRequest{
		Text:          req.Text,
		Language:      req.Language,
		VoiceID:       req.VoiceID,
		CustomVoiceID: req.CustomVoiceID,
		SampleRate:    req.SampleRate,
		OutputFormat:  req.OutputFormat,
		RequestID:     requestID,
	}

	if req.Emotion != nil {
		ttsReq.Emotion = tts.EmotionParams{
			Label:  req.Emotion.Label,
			Pitch:  req.Emotion.Pitch,
			Speed:  req.Emotion.Speed,
			Energy: req.Emotion.Energy,
		}
	}

	// Synthesize
	result, err := s.engine.Synthesize(ttsReq)
	if err != nil {
		s.logger.Error("synthesis failed", "error", err, "request_id", requestID)
		http.Error(w, fmt.Sprintf(`{"error":"synthesis failed: %s"}`, err), http.StatusInternalServerError)
		return
	}

	latency := time.Since(start)
	s.metrics.RecordSynthesisLatency(latency)
	s.metrics.IncrementRequestCount("http", "synthesize")

	// Encode output
	switch req.OutputFormat {
	case "wav":
		w.Header().Set("Content-Type", "audio/wav")
		w.Header().Set("X-Request-ID", requestID)
		w.Header().Set("X-Latency-Ms", fmt.Sprintf("%d", latency.Milliseconds()))
		if result.CustomVoiceUsed != "" {
			w.Header().Set("X-Custom-Voice-ID", result.CustomVoiceUsed)
			w.Header().Set("X-Voice-Similarity", fmt.Sprintf("%.1f", result.VoiceSimilarity))
		}

		var buf bytes.Buffer
		if err := audio.WriteWAVFile(&buf, result.Samples, result.SampleRate); err != nil {
			http.Error(w, `{"error":"wav encoding failed"}`, http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Length", fmt.Sprintf("%d", buf.Len()))
		w.Write(buf.Bytes())

	case "mp3":
		// MP3 encoding would use lame via cgo or a pure-Go encoder
		// For skeleton: return WAV with appropriate header
		w.Header().Set("Content-Type", "audio/wav")
		w.Header().Set("X-Request-ID", requestID)
		var buf bytes.Buffer
		audio.WriteWAVFile(&buf, result.Samples, result.SampleRate)
		w.Write(buf.Bytes())

	default:
		http.Error(w, `{"error":"unsupported output format"}`, http.StatusBadRequest)
	}

	s.logger.Info("synthesis complete",
		"request_id", requestID,
		"latency_ms", latency.Milliseconds(),
		"model_time_ms", result.ModelTime.Milliseconds(),
		"samples", len(result.Samples),
		"custom_voice", result.CustomVoiceUsed,
		"similarity", result.VoiceSimilarity,
	)
}

func (s *Server) handleVoices(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	presetVoices := []map[string]string{
		{"id": "en_US-lessac-medium", "name": "Lessac", "language": "en", "gender": "Female", "style": "General American English", "type": "preset", "backend": "piper", "offline": "true"},
		{"id": "en_US-ryan-medium", "name": "Ryan", "language": "en-IN", "gender": "Male", "style": "Clear English (Indian accent option)", "type": "preset", "backend": "piper", "offline": "true"},
		{"id": "hi_IN-pratham-medium", "name": "Pratham", "language": "hi", "gender": "Male", "style": "Hindi Male", "type": "preset", "backend": "piper", "offline": "true"},
		{"id": "hi_IN-priyamvada-medium", "name": "Priyamvada", "language": "hi", "gender": "Female", "style": "Hindi Female", "type": "preset", "backend": "piper", "offline": "true"},
		{"id": "hi_IN-rohan-medium", "name": "Rohan", "language": "hi", "gender": "Male", "style": "Hindi Male Alt", "type": "preset", "backend": "piper", "offline": "true"},
		{"id": "te_IN-maya-medium", "name": "Maya", "language": "te", "gender": "Female", "style": "Telugu Female", "type": "preset", "backend": "piper", "offline": "true"},
		{"id": "te_IN-venkatesh-medium", "name": "Venkatesh", "language": "te", "gender": "Male", "style": "Telugu Male", "type": "preset", "backend": "piper", "offline": "true"},
		{"id": "ne_NP-google-medium", "name": "Nepali Google", "language": "ne", "gender": "Female", "style": "Nepali / Marathi / Gujarati", "type": "preset", "backend": "piper", "offline": "true"},
	}

	// Include custom voice profiles
	var customVoices []map[string]interface{}
	mgr := s.engine.VoiceProfiles()
	if mgr != nil {
		for _, p := range mgr.ListProfiles() {
			if p.Status == "trained" {
				customVoices = append(customVoices, map[string]interface{}{
					"id":         p.ID,
					"name":       p.Name,
					"type":       "custom",
					"gender":     p.Characteristics.GenderEstimate,
					"quality":    p.Quality.OverallScore,
					"pitch_hz":   p.Characteristics.MeanPitchHz,
					"created_at": p.CreatedAt.Format(time.RFC3339),
					"backend":    "piper+transform",
					"offline":    "true",
				})
			}
		}
	}

	json.NewEncoder(w).Encode(map[string]interface{}{
		"voices":        presetVoices,
		"custom_voices": customVoices,
		"backend":       "piper",
		"offline":       true,
	})
}

func (s *Server) handleEmotions(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"emotions": []map[string]string{
			{"id": "neutral", "name": "Neutral", "desc": "Natural conversational tone"},
			{"id": "happy", "name": "Happy", "desc": "Upbeat, cheerful delivery"},
			{"id": "sad", "name": "Sad", "desc": "Slow, soft, subdued tone"},
			{"id": "angry", "name": "Angry", "desc": "Forceful, intense delivery"},
			{"id": "excited", "name": "Excited", "desc": "High energy, enthusiastic"},
			{"id": "calm", "name": "Calm", "desc": "Relaxed, soothing pace"},
			{"id": "professional", "name": "Professional", "desc": "Clear, articulate business tone"},
			{"id": "storytelling", "name": "Storytelling", "desc": "Engaging narrative style"},
			{"id": "empathetic", "name": "Empathetic", "desc": "Warm, understanding, gentle"},
			{"id": "urgent", "name": "Urgent", "desc": "Fast-paced, time-sensitive"},
		},
	})
}

// ============ WebSocket Server ============

var upgrader = websocket.Upgrader{
	ReadBufferSize:  1024,
	WriteBufferSize: 65536,
	CheckOrigin: func(r *http.Request) bool {
		return true // Configure for production
	},
}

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

func (s *Server) startWebSocketServer() error {
	mux := http.NewServeMux()
	mux.HandleFunc("/ws", s.handleWebSocket)
	mux.HandleFunc("/ws/testCall", s.handleWebSocketTestCall)
	mux.HandleFunc("/ws/health", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte("ok"))
	})

	s.wsServer = &http.Server{
		Addr:    s.cfg.Server.WebSocketAddr,
		Handler: mux,
	}

	s.logger.Info("WebSocket server listening", "addr", s.cfg.Server.WebSocketAddr)
	return s.wsServer.ListenAndServe()
}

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

func (s *Server) handleWebSocketTestCall(w http.ResponseWriter, r *http.Request) {
	conn, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		s.logger.Error("websocket testCall upgrade failed", "error", err)
		return
	}

	s.logger.Info("websocket testCall client connected", "remote", r.RemoteAddr)

	// Add to connections map
	s.testCallMu.Lock()
	s.testCallConns[conn] = true
	s.testCallMu.Unlock()

	// Keep connection open and listen for close
	for {
		_, _, err := conn.ReadMessage()
		if err != nil {
			break
		}
	}

	// Remove from connections map
	s.testCallMu.Lock()
	delete(s.testCallConns, conn)
	s.testCallMu.Unlock()

	conn.Close()
	s.logger.Info("websocket testCall client disconnected", "remote", r.RemoteAddr)
}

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

	// Simultaneously stream to WebSocket and RTP (if configured)
	var rtpFramer *telephony.RTPFramer
	var rtpSender *telephony.PacingSender

	if req.RTP != nil && req.RTP.Enabled {
		rtpFramer = telephony.NewRTPFramer(0) // auto SSRC
		sender, err := telephony.NewPacingSender(req.RTP.TargetAddr, rtpFramer, s.logger)
		if err != nil {
			logger.Warn("RTP sender creation failed", "error", err)
		} else {
			rtpSender = sender
			defer rtpSender.Close()
		}
	}

	// Use real streaming synthesis (sentence-by-sentence via Piper offline)
	seqNum := 0
	wsMu := &sync.Mutex{} // protect concurrent writes

	err := s.engine.SynthesizeWithStreaming(ttsReq, func(chunk audio.AudioChunk) error {
		wsMu.Lock()
		defer wsMu.Unlock()

		// Encode audio as 16-bit PCM WAV for direct browser playback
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

		// Send JSON header
		if err := conn.WriteMessage(websocket.TextMessage, headerBytes); err != nil {
			return fmt.Errorf("ws write header: %w", err)
		}

		// Send binary WAV data (browser can decode directly)
		if err := conn.WriteMessage(websocket.BinaryMessage, wavBuf.Bytes()); err != nil {
			return fmt.Errorf("ws write audio: %w", err)
		}

		// RTP fan-out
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
		// Fallback to non-streaming synthesis
		s.handleWSSynthesizeFallback(conn, req, start)
		return
	}

	// Send completion message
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

	logger.Info("streaming synthesis complete",
		"latency_ms", latency.Milliseconds(),
		"chunks", seqNum,
	)
}

// handleWSSynthesizeFallback handles synthesis when streaming is unavailable.
func (s *Server) handleWSSynthesizeFallback(conn *websocket.Conn, req *WSRequest, start time.Time) {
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

func (s *Server) sendWSError(conn *websocket.Conn, requestID, code, message string) {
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
		"version":        "0.1.0",
		"models_loaded":  s.engine.ModelCount(),
		"uptime_seconds": int(time.Since(s.startTime).Seconds()),
	}
	data, _ := json.Marshal(resp)
	conn.WriteMessage(websocket.TextMessage, data)
}

// ============ Custom Voice Profile Handlers ============

// handleCustomVoices lists all custom voice profiles or gets a specific one.
func (s *Server) handleCustomVoices(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	mgr := s.engine.VoiceProfiles()
	if mgr == nil {
		http.Error(w, `{"error":"voice profile system not initialized"}`, http.StatusServiceUnavailable)
		return
	}

	// Check for specific profile ID
	id := r.URL.Query().Get("id")
	if id != "" {
		profile, err := mgr.GetProfile(id)
		if err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"profile": profile,
		})
		return
	}

	profiles := mgr.ListProfiles()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"custom_voices": profiles,
		"count":         len(profiles),
	})
}

// handleCustomVoiceUpload handles uploading reference audio for voice cloning.
func (s *Server) handleCustomVoiceUpload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	mgr := s.engine.VoiceProfiles()
	if mgr == nil {
		http.Error(w, `{"error":"voice profile system not initialized"}`, http.StatusServiceUnavailable)
		return
	}

	// Check if this is a JSON request (file_path mode) vs multipart upload
	contentType := r.Header.Get("Content-Type")
	if strings.HasPrefix(contentType, "application/json") {
		var req struct {
			VoiceID   string `json:"voice_id"`
			VoiceName string `json:"voice_name"`
			FilePath  string `json:"file_path"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"invalid JSON: %s"}`, err.Error()), http.StatusBadRequest)
			return
		}

		if req.FilePath == "" {
			http.Error(w, `{"error":"file_path is required in JSON mode"}`, http.StatusBadRequest)
			return
		}
		if req.VoiceID == "" {
			req.VoiceID = fmt.Sprintf("custom_%d", time.Now().UnixMilli())
		}
		if req.VoiceName == "" {
			req.VoiceName = req.VoiceID
		}

		absPath := req.FilePath
		if !filepath.IsAbs(req.FilePath) {
			absPath = filepath.Join(s.engine.ProjectRoot(), req.FilePath)
		}
		if _, err := os.Stat(absPath); err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"file not found: %s"}`, req.FilePath), http.StatusBadRequest)
			return
		}

		profile, err := mgr.CreateProfile(req.VoiceID, req.VoiceName, absPath)
		if err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusConflict)
			return
		}

		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"status":   "uploaded",
			"voice_id": req.VoiceID,
			"profile":  profile,
			"message":  "Audio file registered. Call /v1/voices/custom/train to analyze and build voice profile.",
		})
		return
	}

	// Parse multipart form (max 50MB)
	if err := r.ParseMultipartForm(50 << 20); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"failed to parse form: %s"}`, err.Error()), http.StatusBadRequest)
		return
	}

	// Get parameters
	voiceID := r.FormValue("voice_id")
	voiceName := r.FormValue("voice_name")
	if voiceID == "" {
		voiceID = fmt.Sprintf("custom_%d", time.Now().UnixMilli())
	}
	if voiceName == "" {
		voiceName = voiceID
	}

	// Get uploaded file
	file, header, err := r.FormFile("audio")
	if err != nil {
		// No file uploaded — check if we should use a project file
		filePath := r.FormValue("file_path")
		if filePath == "" {
			http.Error(w, `{"error":"audio file required (multipart 'audio' field or 'file_path')"}`, http.StatusBadRequest)
			return
		}

		// Use project file directly
		absPath := filePath
		if !filepath.IsAbs(filePath) {
			absPath = filepath.Join(s.engine.ProjectRoot(), filePath)
		}

		if _, err := os.Stat(absPath); err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"file not found: %s"}`, filePath), http.StatusBadRequest)
			return
		}

		// Create profile
		profile, err := mgr.CreateProfile(voiceID, voiceName, absPath)
		if err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusConflict)
			return
		}

		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"status":  "uploaded",
			"profile": profile,
			"message": "Audio file registered. Call /v1/voices/custom/train to analyze and build voice profile.",
		})
		return
	}
	defer file.Close()

	// Save uploaded file
	ext := filepath.Ext(header.Filename)
	if ext == "" {
		ext = ".mp3"
	}
	savedPath := filepath.Join(mgr.UploadDir(), voiceID+ext)
	dst, err := os.Create(savedPath)
	if err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"failed to save file: %s"}`, err.Error()), http.StatusInternalServerError)
		return
	}

	buf := make([]byte, 32*1024)
	var totalBytes int64
	for {
		n, readErr := file.Read(buf)
		if n > 0 {
			if _, writeErr := dst.Write(buf[:n]); writeErr != nil {
				dst.Close()
				http.Error(w, `{"error":"failed to write file"}`, http.StatusInternalServerError)
				return
			}
			totalBytes += int64(n)
		}
		if readErr != nil {
			break
		}
	}
	dst.Close()

	// Create profile
	profile, err := mgr.CreateProfile(voiceID, voiceName, savedPath)
	if err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusConflict)
		return
	}

	s.logger.Info("custom voice audio uploaded",
		"voice_id", voiceID,
		"filename", header.Filename,
		"size", totalBytes)

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":     "uploaded",
		"voice_id":   voiceID,
		"profile":    profile,
		"file_size":  totalBytes,
		"saved_path": savedPath,
		"message":    "Audio uploaded. Call /v1/voices/custom/train to analyze and build voice profile.",
	})
}

// handleCustomVoiceTrain analyzes uploaded audio and builds voice profile.
func (s *Server) handleCustomVoiceTrain(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	mgr := s.engine.VoiceProfiles()
	if mgr == nil {
		http.Error(w, `{"error":"voice profile system not initialized"}`, http.StatusServiceUnavailable)
		return
	}

	var req struct {
		VoiceID string `json:"voice_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"invalid request: %s"}`, err.Error()), http.StatusBadRequest)
		return
	}

	if req.VoiceID == "" {
		http.Error(w, `{"error":"voice_id is required"}`, http.StatusBadRequest)
		return
	}

	profile, err := mgr.GetProfile(req.VoiceID)
	if err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusNotFound)
		return
	}

	// Find the audio file
	audioPath := ""
	searchPaths := []string{
		filepath.Join(mgr.UploadDir(), profile.SourceFile),
		filepath.Join(mgr.UploadDir(), req.VoiceID+".mp3"),
		filepath.Join(mgr.UploadDir(), req.VoiceID+".wav"),
	}
	// Also check project root for files referenced by path
	if s.engine.ProjectRoot() != "" {
		searchPaths = append(searchPaths,
			filepath.Join(s.engine.ProjectRoot(), profile.SourceFile),
			profile.SourceFile, // absolute path
		)
	}

	for _, p := range searchPaths {
		if _, err := os.Stat(p); err == nil {
			audioPath = p
			break
		}
	}

	if audioPath == "" {
		http.Error(w, `{"error":"audio file not found — please upload again"}`, http.StatusNotFound)
		return
	}

	s.logger.Info("training custom voice profile",
		"voice_id", req.VoiceID,
		"audio_path", audioPath)

	// Decode audio (MP3 or WAV)
	var samples []float32
	var sampleRate int
	ext := filepath.Ext(audioPath)

	if ext == ".mp3" {
		samples, sampleRate, err = tts.DecodeMP3ToFloat32(audioPath)
		if err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"failed to decode MP3: %s"}`, err.Error()), http.StatusInternalServerError)
			return
		}
	} else {
		// WAV file
		samples, sampleRate, err = readWAVSamples(audioPath)
		if err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"failed to read WAV: %s"}`, err.Error()), http.StatusInternalServerError)
			return
		}
	}

	if len(samples) == 0 {
		http.Error(w, `{"error":"no audio data decoded"}`, http.StatusBadRequest)
		return
	}

	// Resample to 22050 if needed
	if sampleRate != 22050 && sampleRate > 0 {
		resampler := audio.NewResampler(sampleRate, 22050, audio.QualityHigh)
		samples = resampler.Process(samples)
		resampler.Close()
		sampleRate = 22050
	}

	// Run analysis and build profile
	if err := mgr.AnalyzeAndBuild(req.VoiceID, samples, sampleRate); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"analysis failed: %s"}`, err.Error()), http.StatusInternalServerError)
		return
	}

	// Get updated profile
	updatedProfile, _ := mgr.GetProfile(req.VoiceID)

	s.logger.Info("custom voice profile trained",
		"voice_id", req.VoiceID,
		"quality", updatedProfile.Quality.OverallScore,
		"gender", updatedProfile.Characteristics.GenderEstimate,
		"pitch_hz", updatedProfile.Characteristics.MeanPitchHz)

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":  "trained",
		"profile": updatedProfile,
		"message": fmt.Sprintf("Voice profile trained! Quality: %.0f%%. Use custom_voice_id='%s' in synthesis requests.", updatedProfile.Quality.OverallScore, req.VoiceID),
	})
}

// handleCustomVoiceDelete removes a custom voice profile.
func (s *Server) handleCustomVoiceDelete(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost && r.Method != http.MethodDelete {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	mgr := s.engine.VoiceProfiles()
	if mgr == nil {
		http.Error(w, `{"error":"voice profile system not initialized"}`, http.StatusServiceUnavailable)
		return
	}

	var req struct {
		VoiceID string `json:"voice_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"invalid request: %s"}`, err.Error()), http.StatusBadRequest)
		return
	}

	if err := mgr.DeleteProfile(req.VoiceID); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusNotFound)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":   "deleted",
		"voice_id": req.VoiceID,
	})
}

// handleCustomVoiceTest tests a custom voice profile with a sample phrase.
func (s *Server) handleCustomVoiceTest(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	var req struct {
		VoiceID  string `json:"voice_id"`
		Text     string `json:"text"`
		Language string `json:"language"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"invalid request: %s"}`, err.Error()), http.StatusBadRequest)
		return
	}

	if req.VoiceID == "" {
		http.Error(w, `{"error":"voice_id is required"}`, http.StatusBadRequest)
		return
	}
	if req.Text == "" {
		req.Text = "Hello, this is a test of the custom voice profile."
	}
	if req.Language == "" {
		req.Language = "en"
	}

	start := time.Now()
	ttsReq := &tts.SynthesisRequest{
		Text:          req.Text,
		Language:      req.Language,
		CustomVoiceID: req.VoiceID,
		SampleRate:    22050,
		OutputFormat:  "wav",
		RequestID:     uuid.New().String(),
	}

	result, err := s.engine.Synthesize(ttsReq)
	if err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"synthesis failed: %s"}`, err.Error()), http.StatusInternalServerError)
		return
	}

	latency := time.Since(start)

	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("X-Request-ID", ttsReq.RequestID)
	w.Header().Set("X-Latency-Ms", fmt.Sprintf("%d", latency.Milliseconds()))
	w.Header().Set("X-Custom-Voice-ID", req.VoiceID)
	w.Header().Set("X-Voice-Similarity", fmt.Sprintf("%.1f", result.VoiceSimilarity))

	var buf bytes.Buffer
	audio.WriteWAVFile(&buf, result.Samples, result.SampleRate)
	w.Header().Set("Content-Length", fmt.Sprintf("%d", buf.Len()))
	w.Write(buf.Bytes())
}

// handleCustomVoiceAudio serves uploaded audio files for browser playback.
func (s *Server) handleCustomVoiceAudio(w http.ResponseWriter, r *http.Request) {
	mgr := s.engine.VoiceProfiles()
	if mgr == nil {
		http.NotFound(w, r)
		return
	}

	// Extract filename from path: /v1/voices/custom/audio/{filename}
	prefix := "/v1/voices/custom/audio/"
	filename := r.URL.Path[len(prefix):]
	if filename == "" {
		http.NotFound(w, r)
		return
	}

	filePath := filepath.Join(mgr.UploadDir(), filename)
	if _, err := os.Stat(filePath); err != nil {
		// Try project root
		filePath = filepath.Join(s.engine.ProjectRoot(), filename)
		if _, err := os.Stat(filePath); err != nil {
			http.NotFound(w, r)
			return
		}
	}

	http.ServeFile(w, r, filePath)
}

// readWAVSamples reads a WAV file and returns float32 samples and sample rate.
func readWAVSamples(path string) ([]float32, int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, err
	}

	if len(data) < 44 {
		return nil, 0, fmt.Errorf("WAV file too small")
	}

	if string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, 0, fmt.Errorf("not a valid WAV file")
	}

	sampleRate := int(binary.LittleEndian.Uint32(data[24:28]))

	// Find data chunk
	dataOffset := -1
	dataSize := 0
	for i := 12; i < len(data)-8; {
		chunkID := string(data[i : i+4])
		chunkSize := int(binary.LittleEndian.Uint32(data[i+4 : i+8]))
		if chunkID == "data" {
			dataOffset = i + 8
			dataSize = chunkSize
			break
		}
		i += 8 + chunkSize
		if i%2 != 0 {
			i++
		}
	}

	if dataOffset < 0 {
		return nil, 0, fmt.Errorf("no data chunk in WAV")
	}

	if dataOffset+dataSize > len(data) {
		dataSize = len(data) - dataOffset
	}

	numSamples := dataSize / 2
	samples := make([]float32, numSamples)
	for i := 0; i < numSamples; i++ {
		offset := dataOffset + i*2
		if offset+2 > len(data) {
			break
		}
		sample16 := int16(binary.LittleEndian.Uint16(data[offset : offset+2]))
		samples[i] = float32(sample16) / 32768.0
	}

	return samples, sampleRate, nil
}

// handleConvertAndSend performs TTS synthesis and broadcasts audio chunks over WebSocket.
func (s *Server) handleConvertAndSend(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	var req struct {
		CallID       string                 `json:"callId"`
		Text         string                 `json:"text"`
		Language     string                 `json:"language"`
		OutputFormat string                 `json:"output_format"`
		SampleRate   int                    `json:"sample_rate"`
		VoiceID      string                 `json:"voice_id"`
		Emotion      map[string]interface{} `json:"emotion"`
		CustomVoiceID string                `json:"custom_voice_id"`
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

	// Build synthesis request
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

	// Start streaming synthesis
	go func() {
		var seqNum uint32
		err := s.engine.SynthesizeWithStreaming(ttsReq, func(chunk audio.AudioChunk) error {
			// Chunk the sentence audio into smaller pieces for real-time streaming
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

				// Extract sub-chunk samples
				subSamples := chunk.Samples[offset:end]

				// Convert float32 samples to 16-bit PCM binary
				audioData := make([]byte, len(subSamples)*2)
				for i, sample := range subSamples {
					// Clamp and convert
					clamped := float32(math.Max(float64(-1.0), math.Min(float64(1.0), float64(sample))))
					int16Sample := int16(clamped * 32767.0)
					binary.LittleEndian.PutUint16(audioData[i*2:], uint16(int16Sample))
				}

				// Build WebSocket message
				wsMessage := map[string]interface{}{
					"type":       "audio_chunk",
					"callId":     req.CallID,
					"seqNum":     int(seqNum),
					"sampleRate": chunk.SampleRate,
					"isFinal":    chunk.Final && (offset+chunkSize >= totalSamples),
					"timestamp":  time.Now().UnixNano(),
					"audioData":  base64.StdEncoding.EncodeToString(audioData),
				}

				// Broadcast to all testCall WebSocket connections
				s.testCallMu.RLock()
				for conn := range s.testCallConns {
					// Send JSON message with base64-encoded audio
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

	// Respond immediately
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status": "streaming",
		"callId": req.CallID,
	})
}

// ============ gRPC Server ============

func (s *Server) startGRPCServer() error {
	ln, err := net.Listen("tcp", s.cfg.Server.GRPCAddr)
	if err != nil {
		return fmt.Errorf("grpc listen: %w", err)
	}
	s.grpcLn = ln

	s.logger.Info("gRPC server listening", "addr", s.cfg.Server.GRPCAddr)

	// In production: register TTS and Voice services with gRPC server
	// grpcServer := grpc.NewServer(opts...)
	// pb.RegisterTTSServiceServer(grpcServer, s)
	// pb.RegisterVoiceServiceServer(grpcServer, s)
	// return grpcServer.Serve(ln)

	// For skeleton: simple TCP listener that accepts connections
	for {
		conn, err := ln.Accept()
		if err != nil {
			return nil // listener closed
		}
		conn.Close() // placeholder
	}
}

// ============ Debug UI ============

func (s *Server) handleDebugUI(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" && r.URL.Path != "/ui" {
		http.NotFound(w, r)
		return
	}

	// Try to find web/index.html relative to the executable or working directory
	searchPaths := []string{}

	// From working directory
	if wd, err := os.Getwd(); err == nil {
		searchPaths = append(searchPaths, filepath.Join(wd, "web", "index.html"))
	}

	// From executable directory
	if exePath, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exePath)
		searchPaths = append(searchPaths,
			filepath.Join(exeDir, "web", "index.html"),
			filepath.Join(exeDir, "..", "web", "index.html"),
			filepath.Join(exeDir, "..", "..", "web", "index.html"),
		)
	}

	for _, p := range searchPaths {
		if data, err := os.ReadFile(p); err == nil {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			w.Write(data)
			return
		}
	}

	// Fallback: minimal redirect page
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Write([]byte(`<html><body style="background:#0f172a;color:#e2e8f0;font-family:sans-serif;padding:40px">
<h1>TTS Engine</h1><p>Debug UI (web/index.html) not found. API endpoints:</p>
<ul><li><a href="/health">/health</a></li><li><a href="/v1/status">/v1/status</a></li>
<li><a href="/v1/voices">/v1/voices</a></li><li>POST /v1/synthesize</li></ul></body></html>`))
}

// ============ Middleware ============

func (s *Server) requestIDMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestID := r.Header.Get("X-Request-ID")
		if requestID == "" {
			requestID = uuid.New().String()
		}
		w.Header().Set("X-Request-ID", requestID)
		r.Header.Set("X-Request-ID", requestID)
		next.ServeHTTP(w, r)
	})
}

func (s *Server) authMiddleware(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !s.cfg.Security.JWTEnabled {
			next(w, r)
			return
		}

		authHeader := r.Header.Get("Authorization")
		if authHeader == "" {
			http.Error(w, `{"error":"authorization required"}`, http.StatusUnauthorized)
			return
		}

		// JWT validation would go here
		// token, err := jwt.Parse(authHeader[7:], ...)
		next(w, r)
	}
}

// float32ToBytes converts a float32 to its little-endian byte representation.
func float32ToBytes(f float32) []byte {
	b := make([]byte, 4)
	binary.LittleEndian.PutUint32(b, math.Float32bits(f))
	return b
}
