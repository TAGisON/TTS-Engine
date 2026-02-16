// Package server — route registration (SoC from server.go).
package server

import "net/http"

// registerHTTPRoutes registers all REST/HTTP routes on the given mux.
func (s *Server) registerHTTPRoutes(mux *http.ServeMux) {
	// Health (no auth) — aliased for K8s probes
	mux.HandleFunc("/v1/health", s.handleHealth)
	mux.HandleFunc("/health", s.handleHealth)

	// Status
	mux.HandleFunc("/v1/status", s.authMiddleware(s.handleStatus))

	// Synthesize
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

	// Custom voice audio playback
	mux.HandleFunc("/v1/voices/custom/audio/", s.handleCustomVoiceAudio)

	// Training API
	mux.HandleFunc("/v1/training/start", s.authMiddleware(s.handleTrainingStart))
	mux.HandleFunc("/v1/training/jobs", s.authMiddleware(s.handleTrainingJobs))
	mux.HandleFunc("/v1/training/jobs/", s.authMiddleware(s.handleTrainingJobDetail))
	mux.HandleFunc("/v1/training/cancel", s.authMiddleware(s.handleTrainingCancel))
	mux.HandleFunc("/v1/training/stream", s.handleTrainingStream) // SSE, no auth for UI

	// ConvertAndSend (streaming via testCall WS)
	mux.HandleFunc("/v1/convertAndSend/", s.authMiddleware(s.handleConvertAndSend))

	// Debug UI — static (no auth for local development)
	mux.HandleFunc("/", s.handleDebugUI)
	mux.HandleFunc("/ui", s.handleDebugUI)
}

// registerWSRoutes registers WebSocket routes on the given mux.
func (s *Server) registerWSRoutes(mux *http.ServeMux) {
	mux.HandleFunc("/ws", s.handleWebSocket)
	mux.HandleFunc("/ws/testCall", s.handleWebSocketTestCall)
	mux.HandleFunc("/ws/training", s.handleWebSocketTraining)
	mux.HandleFunc("/ws/health", func(w http.ResponseWriter, _ *http.Request) {
		w.Write([]byte("ok"))
	})
}
