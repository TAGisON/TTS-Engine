package server

import (
	"encoding/json"
	"net/http"
	"strings"
)

// handleListLanguages returns all supported languages with metadata.
// GET /v1/languages
func (s *Server) handleListLanguages(w http.ResponseWriter, r *http.Request) {
	languages := s.engine.ListLanguages()

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"languages": languages,
		"total":     len(languages),
	})
}

// handleListModels returns available models, optionally filtered.
// GET /v1/models?language=hi_IN&backend=piper
func (s *Server) handleListModels(w http.ResponseWriter, r *http.Request) {
	language := r.URL.Query().Get("language")
	backend := r.URL.Query().Get("backend")

	models := s.engine.ListModels(language, backend)

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"models": models,
		"total":  len(models),
	})
}

// handleGetModel returns details about a specific model.
// GET /v1/models/{model_id}
func (s *Server) handleGetModel(w http.ResponseWriter, r *http.Request) {
	// Extract model ID from path
	path := strings.TrimPrefix(r.URL.Path, "/v1/models/")
	path = strings.TrimSuffix(path, "/status")
	modelID := strings.TrimSuffix(path, "/download")

	if modelID == "" {
		http.Error(w, `{"error": "model_id required"}`, http.StatusBadRequest)
		return
	}

	model, err := s.engine.GetModel(modelID)
	if err != nil {
		http.Error(w, `{"error": "`+err.Error()+`"}`, http.StatusNotFound)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(model)
}

// handleDownloadModel initiates a model download.
// POST /v1/models/{model_id}/download
func (s *Server) handleDownloadModel(w http.ResponseWriter, r *http.Request) {
	// Extract model ID from path
	path := strings.TrimPrefix(r.URL.Path, "/v1/models/")
	modelID := strings.TrimSuffix(path, "/download")

	if modelID == "" {
		http.Error(w, `{"error": "model_id required"}`, http.StatusBadRequest)
		return
	}

	status, err := s.engine.DownloadModel(modelID)
	if err != nil {
		http.Error(w, `{"error": "`+err.Error()+`"}`, http.StatusBadRequest)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusAccepted)
	json.NewEncoder(w).Encode(status)
}

// handleModelDownloadStatus returns the status of a model download.
// GET /v1/models/{model_id}/status
func (s *Server) handleModelDownloadStatus(w http.ResponseWriter, r *http.Request) {
	path := strings.TrimPrefix(r.URL.Path, "/v1/models/")
	modelID := strings.TrimSuffix(path, "/status")

	if modelID == "" {
		http.Error(w, `{"error": "model_id required"}`, http.StatusBadRequest)
		return
	}

	status, err := s.engine.GetDownloadStatus(modelID)
	if err != nil {
		http.Error(w, `{"error": "`+err.Error()+`"}`, http.StatusNotFound)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(status)
}

// handleTransliterate converts Romanized text to native script.
// POST /v1/transliterate
func (s *Server) handleTransliterate(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Text     string `json:"text"`
		Language string `json:"language"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, `{"error": "invalid request body"}`, http.StatusBadRequest)
		return
	}

	if req.Text == "" {
		http.Error(w, `{"error": "text is required"}`, http.StatusBadRequest)
		return
	}
	if req.Language == "" {
		http.Error(w, `{"error": "language is required"}`, http.StatusBadRequest)
		return
	}

	result, err := s.engine.Transliterate(req.Text, req.Language)
	if err != nil {
		http.Error(w, `{"error": "`+err.Error()+`"}`, http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(result)
}

// handleBackendStatus returns the status of all TTS backends.
// GET /v1/backends
func (s *Server) handleBackendStatus(w http.ResponseWriter, r *http.Request) {
	backends := s.engine.BackendStatus()

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"backends": backends,
	})
}

// handleDeviceInfo returns detected hardware information.
// GET /v1/device
func (s *Server) handleDeviceInfo(w http.ResponseWriter, r *http.Request) {
	deviceInfo := s.engine.DeviceInfo()

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(deviceInfo)
}

// handlePacePresets returns available speed presets.
// GET /v1/pace/presets
func (s *Server) handlePacePresets(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"presets": s.engine.PacePresets(),
	})
}
