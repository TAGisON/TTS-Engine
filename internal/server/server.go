// Package server provides the main server that multiplexes gRPC, WebSocket, and HTTP.
//
// Handler files:
//   - handlers_tts.go    — health, status, synthesize, voices, emotions
//   - handlers_voice.go  — custom voice CRUD (upload, train, delete, test)
//   - handlers_ws.go     — WebSocket, testCall, convertAndSend
//   - handlers_training.go — training API, SSE progress stream
//   - handlers_ui.go     — debug UI
//   - middleware.go       — requestID, auth, CORS
//   - routes.go           — route registration
package server

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"net"
	"net/http"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"github.com/tts-engine/tts-engine/internal/config"
	"github.com/tts-engine/tts-engine/internal/logging"
	"github.com/tts-engine/tts-engine/internal/metrics"
	"github.com/tts-engine/tts-engine/internal/training"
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

	// Training WebSocket connections for progress broadcasting
	trainingConns map[*websocket.Conn]bool
	trainingMu    sync.RWMutex

	// Training pipeline
	trainingPipeline *training.Pipeline
}

// New creates a new server instance.
func New(cfg *config.Config, engine *tts.Engine, logger *logging.Logger, m *metrics.Metrics) (*Server, error) {
	s := &Server{
		cfg:           cfg,
		engine:        engine,
		logger:        logger.WithComponent("server"),
		metrics:       m,
		startTime:     time.Now(),
		testCallConns: make(map[*websocket.Conn]bool),
		trainingConns: make(map[*websocket.Conn]bool),
	}

	// Initialize training pipeline if enabled
	if cfg.Training.Enabled {
		projectRoot := engine.ProjectRoot()
		pipeline, err := training.NewPipeline(cfg.Training, projectRoot, logger)
		if err != nil {
			logger.Warn("training pipeline init failed, training disabled", "error", err)
		} else {
			s.trainingPipeline = pipeline
			// Register progress callback to broadcast to WS clients
			pipeline.OnProgress(s.broadcastTrainingProgress)
			logger.Info("training pipeline initialized",
				"epochs", cfg.Training.Epochs,
				"quality_target", cfg.Training.QualityTarget,
				"base_model", cfg.Training.BaseModel)
		}
	}

	return s, nil
}

// TrainingPipeline returns the training pipeline (may be nil).
func (s *Server) TrainingPipeline() *training.Pipeline {
	return s.trainingPipeline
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

// ============ Server startups ============

func (s *Server) startHTTPServer() error {
	mux := http.NewServeMux()
	s.registerHTTPRoutes(mux)

	s.httpServer = &http.Server{
		Addr:         s.cfg.Server.HTTPAddr,
		Handler:      s.corsMiddleware(s.requestLoggingMiddleware(s.requestIDMiddleware(mux))),
		ReadTimeout:  s.cfg.Server.ReadTimeout,
		WriteTimeout: s.cfg.Server.WriteTimeout,
	}

	s.logger.Info("HTTP server listening", "addr", s.cfg.Server.HTTPAddr)
	return s.httpServer.ListenAndServe()
}

func (s *Server) startWebSocketServer() error {
	mux := http.NewServeMux()
	s.registerWSRoutes(mux)

	s.wsServer = &http.Server{
		Addr:    s.cfg.Server.WebSocketAddr,
		Handler: mux,
	}

	s.logger.Info("WebSocket server listening", "addr", s.cfg.Server.WebSocketAddr)
	return s.wsServer.ListenAndServe()
}

func (s *Server) startGRPCServer() error {
	ln, err := net.Listen("tcp", s.cfg.Server.GRPCAddr)
	if err != nil {
		return fmt.Errorf("grpc listen: %w", err)
	}
	s.grpcLn = ln

	s.logger.Info("gRPC server listening", "addr", s.cfg.Server.GRPCAddr)

	// In production: register TTS and Voice services with gRPC server
	for {
		conn, err := ln.Accept()
		if err != nil {
			return nil // listener closed
		}
		conn.Close() // placeholder
	}
}

// ============ Shared utilities ============

// float32ToBytes converts a float32 to its little-endian byte representation.
func float32ToBytes(f float32) []byte {
	b := make([]byte, 4)
	binary.LittleEndian.PutUint32(b, math.Float32bits(f))
	return b
}
