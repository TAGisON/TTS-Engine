// Package server — TTS handlers: health, status, synthesize, voices, emotions (SoC from server.go).
package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"runtime"
	"time"

	"github.com/google/uuid"
	"github.com/tts-engine/tts-engine/internal/audio"
	"github.com/tts-engine/tts-engine/internal/tts"
)

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":  "healthy",
		"version": "0.2.0",
	})
}

func (s *Server) handleStatus(w http.ResponseWriter, _ *http.Request) {
	var memStats runtime.MemStats
	runtime.ReadMemStats(&memStats)

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":         "healthy",
		"version":        "0.2.0",
		"models_loaded":  s.engine.ModelCount(),
		"uptime_seconds": int(time.Since(s.startTime).Seconds()),
		"training": map[string]interface{}{
			"enabled":    s.trainingPipeline != nil,
			"active_job": s.activeTrainingJobID(),
		},
		"resources": map[string]interface{}{
			"memory_mb":  memStats.Alloc / 1024 / 1024,
			"goroutines": runtime.NumGoroutine(),
			"num_cpu":    runtime.NumCPU(),
		},
	})
}

// activeTrainingJobID returns the ID of the currently running training job, if any.
func (s *Server) activeTrainingJobID() string {
	if s.trainingPipeline == nil {
		return ""
	}
	for _, j := range s.trainingPipeline.ListJobs() {
		if j.Status == "preprocessing" || j.Status == "preparing" ||
			j.Status == "training" || j.Status == "exporting" || j.Status == "validating" {
			return j.ID
		}
	}
	return ""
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
	Speed         float64            `json:"speed"`         // 0.25-4.0x, 1.0=normal
	Transliterate *bool              `json:"transliterate"` // auto-detect if nil
	Backend       string             `json:"backend"`       // force specific backend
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

	s.logger.Infow("synthesize_request",
		"request_id", requestID,
		"remote_addr", r.RemoteAddr,
		"content_length", r.ContentLength,
	)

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

	// Apply speed (has priority over emotion speed)
	if req.Speed > 0 {
		ttsReq.Emotion.Speed = float32(req.Speed)
	}

	// Auto-transliterate if needed
	transliterated := false
	translitMethod := ""
	if s.engine.TransliteratorInstance() != nil {
		shouldTransliterate := false
		if req.Transliterate != nil {
			shouldTransliterate = *req.Transliterate
		} else {
			// Auto-detect
			shouldTransliterate = s.engine.TransliteratorInstance().NeedsTransliteration(req.Text, req.Language)
		}

		if shouldTransliterate {
			result, err := s.engine.Transliterate(req.Text, req.Language)
			if err == nil && result.TransliteratedText != "" {
				ttsReq.Text = result.TransliteratedText
				transliterated = true
				translitMethod = result.Method
				s.logger.Info("text transliterated",
					"language", req.Language, "method", result.Method,
					"request_id", requestID)
			}
		}
	}

	result, err := s.engine.Synthesize(ttsReq)
	if err != nil {
		s.logger.Error("synthesis failed", "error", err, "request_id", requestID)
		http.Error(w, fmt.Sprintf(`{"error":"synthesis failed: %s"}`, err), http.StatusInternalServerError)
		return
	}

	latency := time.Since(start)
	s.metrics.RecordSynthesisLatency(latency)
	s.metrics.IncrementRequestCount("http", "synthesize")

	switch req.OutputFormat {
	case "wav":
		w.Header().Set("Content-Type", "audio/wav")
		w.Header().Set("X-Request-ID", requestID)
		w.Header().Set("X-Latency-Ms", fmt.Sprintf("%d", latency.Milliseconds()))
		w.Header().Set("X-Backend", s.engine.BackendForLanguage(req.Language))
		if transliterated {
			w.Header().Set("X-Transliterated", "true")
			w.Header().Set("X-Translit-Method", translitMethod)
		}
		if req.Speed > 0 {
			w.Header().Set("X-Speed", fmt.Sprintf("%.2f", req.Speed))
		}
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
		"language", req.Language,
		"speed", req.Speed,
		"transliterated", transliterated,
		"custom_voice", result.CustomVoiceUsed,
		"similarity", result.VoiceSimilarity,
	)
}

func (s *Server) handleVoices(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	// Use multi-backend voice listing if available
	var allVoices interface{}
	if s.engine.Router() != nil {
		langFilter := r.URL.Query().Get("language")
		if langFilter != "" {
			allVoices = s.engine.Router().ListVoicesForLanguage(langFilter)
		} else {
			allVoices = s.engine.Router().ListAllVoices()
		}
	} else {
		// Fallback to hardcoded preset voices
		allVoices = []map[string]string{
			{"id": "en_US-lessac-medium", "name": "Lessac", "language": "en_US", "gender": "Female", "style": "General American English", "type": "preset", "backend": "piper", "offline": "true"},
			{"id": "en_US-ryan-medium", "name": "Ryan", "language": "en_US", "gender": "Male", "style": "Clear English", "type": "preset", "backend": "piper", "offline": "true"},
			{"id": "hi_IN-pratham-medium", "name": "Pratham", "language": "hi_IN", "gender": "Male", "style": "Hindi Male", "type": "preset", "backend": "piper", "offline": "true"},
		}
	}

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
		"voices":        allVoices,
		"custom_voices": customVoices,
		"backends":      s.engine.BackendStatus(),
		"languages":     len(s.engine.ListLanguages()),
		"offline":       true,
	})
}

func (s *Server) handleEmotions(w http.ResponseWriter, _ *http.Request) {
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
