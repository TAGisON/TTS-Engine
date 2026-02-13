// Package server provides the main server that multiplexes gRPC, WebSocket, and HTTP.
package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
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
}

// New creates a new server instance.
func New(cfg *config.Config, engine *tts.Engine, logger *logging.Logger, m *metrics.Metrics) (*Server, error) {
	s := &Server{
		cfg:       cfg,
		engine:    engine,
		logger:    logger.WithComponent("server"),
		metrics:   m,
		startTime: time.Now(),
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
	Text         string             `json:"text"`
	Language     string             `json:"language"`
	VoiceID      string             `json:"voice_id"`
	SampleRate   int                `json:"sample_rate"`
	OutputFormat string             `json:"output_format"`
	Emotion      *SynthesizeEmotion `json:"emotion"`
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
		Text:         req.Text,
		Language:     req.Language,
		VoiceID:      req.VoiceID,
		SampleRate:   req.SampleRate,
		OutputFormat: req.OutputFormat,
		RequestID:    requestID,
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
	)
}

func (s *Server) handleVoices(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"voices": []map[string]string{
			{"id": "en_US-lessac-medium", "name": "Lessac", "language": "en", "gender": "Female", "style": "General American English"},
			{"id": "en_US-ryan-medium", "name": "Ryan", "language": "en-IN", "gender": "Male", "style": "Clear English (Indian accent option)"},
			{"id": "hi_IN-pratham-medium", "name": "Pratham", "language": "hi", "gender": "Male", "style": "Hindi Male"},
			{"id": "hi_IN-priyamvada-medium", "name": "Priyamvada", "language": "hi", "gender": "Female", "style": "Hindi Female"},
			{"id": "hi_IN-rohan-medium", "name": "Rohan", "language": "hi", "gender": "Male", "style": "Hindi Male Alt"},
			{"id": "te_IN-maya-medium", "name": "Maya", "language": "te", "gender": "Female", "style": "Telugu Female"},
			{"id": "te_IN-venkatesh-medium", "name": "Venkatesh", "language": "te", "gender": "Male", "style": "Telugu Male"},
			{"id": "ne_NP-google-medium", "name": "Nepali Google", "language": "ne", "gender": "Female", "style": "Nepali / Marathi / Gujarati"},
		},
		"backend": "piper",
		"offline": true,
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
	Type       string             `json:"type"`
	RequestID  string             `json:"request_id"`
	Text       string             `json:"text"`
	Language   string             `json:"language"`
	VoiceID    string             `json:"voice_id"`
	SampleRate int                `json:"sample_rate"`
	Format     string             `json:"output_format"`
	Streaming  bool               `json:"streaming"`
	Emotion    *SynthesizeEmotion `json:"emotion"`
	RTP        *WSRTPConfig       `json:"rtp"`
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
		Text:       req.Text,
		Language:   req.Language,
		VoiceID:    req.VoiceID,
		SampleRate: req.SampleRate,
		Streaming:  true,
		RequestID:  req.RequestID,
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
		Text:       req.Text,
		Language:   req.Language,
		VoiceID:    req.VoiceID,
		SampleRate: req.SampleRate,
		Streaming:  false,
		RequestID:  req.RequestID,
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
