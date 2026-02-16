// Package server — custom voice profile handlers (SoC from server.go).
package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/tts-engine/tts-engine/internal/audio"
	"github.com/tts-engine/tts-engine/internal/pool"
	"github.com/tts-engine/tts-engine/internal/tts"
)

// handleCustomVoices lists all custom voice profiles or gets a specific one.
func (s *Server) handleCustomVoices(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	s.logger.Infow("custom_voices_list",
		"request_id", r.Header.Get("X-Request-ID"),
		"remote_addr", r.RemoteAddr,
		"query_id", r.URL.Query().Get("id"),
	)

	mgr := s.engine.VoiceProfiles()
	if mgr == nil {
		http.Error(w, `{"error":"voice profile system not initialized"}`, http.StatusServiceUnavailable)
		return
	}

	id := r.URL.Query().Get("id")
	if id != "" {
		profile, err := mgr.GetProfile(id)
		if err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{"profile": profile})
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

	contentType := r.Header.Get("Content-Type")
	if strings.HasPrefix(contentType, "application/json") {
		s.handleVoiceUploadJSON(w, r, mgr)
		return
	}
	s.handleVoiceUploadMultipart(w, r, mgr)
}

func (s *Server) handleVoiceUploadJSON(w http.ResponseWriter, r *http.Request, mgr *tts.VoiceProfileManager) {
	s.logger.Infow("voice_upload_json",
		"request_id", r.Header.Get("X-Request-ID"),
		"remote_addr", r.RemoteAddr,
	)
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
}

func (s *Server) handleVoiceUploadMultipart(w http.ResponseWriter, r *http.Request, mgr *tts.VoiceProfileManager) {
	if err := r.ParseMultipartForm(50 << 20); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"failed to parse form: %s"}`, err.Error()), http.StatusBadRequest)
		return
	}

	voiceID := r.FormValue("voice_id")
	voiceName := r.FormValue("voice_name")
	if voiceID == "" {
		voiceID = fmt.Sprintf("custom_%d", time.Now().UnixMilli())
	}
	if voiceName == "" {
		voiceName = voiceID
	}

	file, header, err := r.FormFile("audio")
	if err != nil {
		filePath := r.FormValue("file_path")
		if filePath == "" {
			http.Error(w, `{"error":"audio file required (multipart 'audio' field or 'file_path')"}`, http.StatusBadRequest)
			return
		}
		absPath := filePath
		if !filepath.IsAbs(filePath) {
			absPath = filepath.Join(s.engine.ProjectRoot(), filePath)
		}
		if _, err := os.Stat(absPath); err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"file not found: %s"}`, filePath), http.StatusBadRequest)
			return
		}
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

	// Locate audio file
	audioPath := s.resolveVoiceAudioPath(profile.SourceFile, req.VoiceID, mgr)
	if audioPath == "" {
		http.Error(w, `{"error":"audio file not found — please upload again"}`, http.StatusNotFound)
		return
	}

	s.logger.Info("training custom voice profile",
		"voice_id", req.VoiceID,
		"audio_path", audioPath)

	// Decode audio using shared pool utilities
	var samples []float32
	var sampleRate int
	ext := filepath.Ext(audioPath)

	if ext == ".mp3" {
		samples, sampleRate, err = tts.DecodeMP3ToFloat32(audioPath)
	} else {
		samples, sampleRate, err = pool.ReadWAVFile(audioPath)
	}
	if err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"failed to decode audio: %s"}`, err.Error()), http.StatusInternalServerError)
		return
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

	if err := mgr.AnalyzeAndBuild(req.VoiceID, samples, sampleRate); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"analysis failed: %s"}`, err.Error()), http.StatusInternalServerError)
		return
	}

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

	s.logger.Infow("voice_profile_deleted",
		"voice_id", req.VoiceID,
		"request_id", r.Header.Get("X-Request-ID"),
		"remote_addr", r.RemoteAddr,
	)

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

	s.logger.Infow("custom_voice_test",
		"request_id", r.Header.Get("X-Request-ID"),
		"remote_addr", r.RemoteAddr,
	)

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
	s.logger.Infow("custom_voice_audio_request",
		"request_id", r.Header.Get("X-Request-ID"),
		"path", r.URL.Path,
		"remote_addr", r.RemoteAddr,
	)
	mgr := s.engine.VoiceProfiles()
	if mgr == nil {
		http.NotFound(w, r)
		return
	}

	prefix := "/v1/voices/custom/audio/"
	filename := r.URL.Path[len(prefix):]
	if filename == "" {
		http.NotFound(w, r)
		return
	}

	filePath := filepath.Join(mgr.UploadDir(), filename)
	if _, err := os.Stat(filePath); err != nil {
		filePath = filepath.Join(s.engine.ProjectRoot(), filename)
		if _, err := os.Stat(filePath); err != nil {
			http.NotFound(w, r)
			return
		}
	}

	http.ServeFile(w, r, filePath)
}

// resolveVoiceAudioPath tries multiple locations to find the voice's audio file.
func (s *Server) resolveVoiceAudioPath(sourceFile, voiceID string, mgr *tts.VoiceProfileManager) string {
	searchPaths := []string{
		filepath.Join(mgr.UploadDir(), sourceFile),
		filepath.Join(mgr.UploadDir(), voiceID+".mp3"),
		filepath.Join(mgr.UploadDir(), voiceID+".wav"),
	}
	if s.engine.ProjectRoot() != "" {
		searchPaths = append(searchPaths,
			filepath.Join(s.engine.ProjectRoot(), sourceFile),
			sourceFile, // absolute path
		)
	}
	for _, p := range searchPaths {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}
