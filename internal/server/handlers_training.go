// Package server — training API + SSE streaming handlers.
package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/gorilla/websocket"
	"github.com/tts-engine/tts-engine/internal/training"
)

// handleTrainingStart starts a new voice model training job.
//
//	POST /v1/training/start
//	Body: { "voice_id": "...", "voice_name": "...", "audio_path": "...", "epochs": 500, ... }
func (s *Server) handleTrainingStart(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	if s.trainingPipeline == nil {
		http.Error(w, `{"error":"training not enabled — set training.enabled=true in config"}`, http.StatusServiceUnavailable)
		return
	}

	var req struct {
		VoiceID       string  `json:"voice_id"`
		VoiceName     string  `json:"voice_name"`
		AudioPath     string  `json:"audio_path"`
		Epochs        int     `json:"epochs"`
		BatchSize     int     `json:"batch_size"`
		LearningRate  float64 `json:"learning_rate"`
		QualityTarget float64 `json:"quality_target"`
		MaxHours      float64 `json:"max_hours"`
		BaseModel     string  `json:"base_model"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"invalid request: %s"}`, err.Error()), http.StatusBadRequest)
		return
	}

	if req.VoiceID == "" || req.AudioPath == "" {
		http.Error(w, `{"error":"voice_id and audio_path are required"}`, http.StatusBadRequest)
		return
	}
	if req.VoiceName == "" {
		req.VoiceName = req.VoiceID
	}

	overrides := &training.JobConfig{}
	if req.Epochs > 0 {
		overrides.Epochs = req.Epochs
	}
	if req.BatchSize > 0 {
		overrides.BatchSize = req.BatchSize
	}
	if req.LearningRate > 0 {
		overrides.LearningRate = req.LearningRate
	}
	if req.QualityTarget > 0 {
		overrides.QualityTarget = req.QualityTarget
	}
	if req.MaxHours > 0 {
		overrides.MaxTrainingHours = req.MaxHours
	}
	if req.BaseModel != "" {
		overrides.BaseModel = req.BaseModel
	}

	job, err := s.trainingPipeline.StartTraining(req.VoiceID, req.VoiceName, req.AudioPath, overrides)
	if err != nil {
		reqID := r.Header.Get("X-Request-ID")
		s.logger.Errorw("training_start_failed",
			"voice_id", req.VoiceID,
			"audio_path", req.AudioPath,
			"error", err,
			"request_id", reqID,
		)
		http.Error(w, fmt.Sprintf(`{"error":"failed to start training: %s"}`, err.Error()), http.StatusInternalServerError)
		return
	}

	s.logger.Info("training started via API",
		"job_id", job.ID,
		"voice_id", req.VoiceID,
		"epochs", job.Config.Epochs)

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusAccepted)
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":  "started",
		"job_id":  job.ID,
		"job":     job,
		"message": fmt.Sprintf("Training started for voice '%s'. Use /v1/training/stream?job_id=%s to monitor progress.", req.VoiceID, job.ID),
	})
}

// handleTrainingJobs lists all training jobs.
//
//	GET /v1/training/jobs
func (s *Server) handleTrainingJobs(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	if s.trainingPipeline == nil {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"jobs":    []interface{}{},
			"enabled": false,
		})
		return
	}

	jobs := s.trainingPipeline.ListJobs()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"jobs":    jobs,
		"count":   len(jobs),
		"enabled": true,
	})
}

// handleTrainingJobDetail gets details of a specific training job.
//
//	GET /v1/training/jobs/{id}
func (s *Server) handleTrainingJobDetail(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodDelete {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	// Extract job ID from path: /v1/training/jobs/{id}
	prefix := "/v1/training/jobs/"
	jobID := strings.TrimPrefix(r.URL.Path, prefix)
	if jobID == "" {
		s.handleTrainingJobs(w, r)
		return
	}

	if s.trainingPipeline == nil {
		http.Error(w, `{"error":"training not enabled"}`, http.StatusServiceUnavailable)
		return
	}

	if r.Method == http.MethodDelete {
		if err := s.trainingPipeline.CancelJob(jobID); err != nil {
			http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusNotFound)
			return
		}
		s.logger.Infow("training_cancelled_via_delete",
			"job_id", jobID,
			"request_id", r.Header.Get("X-Request-ID"),
		)
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"status": "cancelled",
			"job_id": jobID,
		})
		return
	}

	job, err := s.trainingPipeline.GetJob(jobID)
	if err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusNotFound)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"job": job,
	})
}

// handleTrainingCancel cancels a training job.
//
//	POST /v1/training/cancel
//	Body: { "job_id": "..." }
func (s *Server) handleTrainingCancel(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	if s.trainingPipeline == nil {
		http.Error(w, `{"error":"training not enabled"}`, http.StatusServiceUnavailable)
		return
	}

	var req struct {
		JobID string `json:"job_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"invalid request: %s"}`, err.Error()), http.StatusBadRequest)
		return
	}

	if err := s.trainingPipeline.CancelJob(req.JobID); err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusNotFound)
		return
	}

	s.logger.Infow("training_cancelled",
		"job_id", req.JobID,
		"request_id", r.Header.Get("X-Request-ID"),
	)

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status": "cancelled",
		"job_id": req.JobID,
	})
}

// handleTrainingStream provides SSE (Server-Sent Events) progress stream.
//
//	GET /v1/training/stream?job_id=...
func (s *Server) handleTrainingStream(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, `{"error":"method not allowed"}`, http.StatusMethodNotAllowed)
		return
	}

	if s.trainingPipeline == nil {
		http.Error(w, `{"error":"training not enabled"}`, http.StatusServiceUnavailable)
		return
	}

	jobID := r.URL.Query().Get("job_id")
	if jobID == "" {
		http.Error(w, `{"error":"job_id query parameter required"}`, http.StatusBadRequest)
		return
	}

	job, err := s.trainingPipeline.GetJob(jobID)
	if err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusNotFound)
		return
	}

	// Set SSE headers
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("Access-Control-Allow-Origin", "*")

	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, `{"error":"streaming not supported"}`, http.StatusInternalServerError)
		return
	}

	// Stream progress updates until job is terminal
	ticker := time.NewTicker(500 * time.Millisecond)
	defer ticker.Stop()

	ctx := r.Context()
	lastProgress := -1.0

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			job, err = s.trainingPipeline.GetJob(jobID)
			if err != nil {
				fmt.Fprintf(w, "event: error\ndata: {\"error\":\"%s\"}\n\n", err.Error())
				flusher.Flush()
				return
			}

			// Only send if progress changed
			if job.Progress != lastProgress || isTerminal(job.Status) {
				data, _ := json.Marshal(map[string]interface{}{
					"job_id":          job.ID,
					"status":          job.Status,
					"progress":        job.Progress,
					"current_step":    job.CurrentStep,
					"current_epoch":   job.CurrentEpoch,
					"total_epochs":    job.TotalEpochs,
					"training_loss":   job.TrainingLoss,
					"validation_loss": job.ValidationLoss,
					"similarity":      job.Similarity,
					"eta":             job.ETA.String(),
					"error":           job.ErrorDetail,
				})
				fmt.Fprintf(w, "event: progress\ndata: %s\n\n", data)
				flusher.Flush()
				lastProgress = job.Progress
			}

			if isTerminal(job.Status) {
				// Send final event
				data, _ := json.Marshal(map[string]interface{}{
					"job_id":     job.ID,
					"status":     job.Status,
					"final":      true,
					"model":      job.OutputModelPath,
					"similarity": job.Similarity,
				})
				fmt.Fprintf(w, "event: complete\ndata: %s\n\n", data)
				flusher.Flush()
				return
			}
		}
	}
}

// broadcastTrainingProgress sends progress updates to all training WS clients.
func (s *Server) broadcastTrainingProgress(job *training.TrainingJob) {
	data, _ := json.Marshal(map[string]interface{}{
		"type":            "training_progress",
		"job_id":          job.ID,
		"voice_id":        job.VoiceID,
		"status":          job.Status,
		"progress":        job.Progress,
		"current_step":    job.CurrentStep,
		"current_epoch":   job.CurrentEpoch,
		"total_epochs":    job.TotalEpochs,
		"training_loss":   job.TrainingLoss,
		"validation_loss": job.ValidationLoss,
		"similarity":      job.Similarity,
		"eta":             job.ETA.String(),
		"error":           job.ErrorDetail,
	})

	s.trainingMu.RLock()
	defer s.trainingMu.RUnlock()

	for conn := range s.trainingConns {
		conn.WriteMessage(websocket.TextMessage, data)
	}
}

func isTerminal(status training.TrainingStatus) bool {
	return status == training.StatusComplete ||
		status == training.StatusFailed ||
		status == training.StatusCancelled
}
