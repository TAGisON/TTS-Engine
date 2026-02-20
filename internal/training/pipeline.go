// Package training provides voice model training pipeline for true voice cloning.
// It orchestrates the full pipeline: audio preprocessing → dataset preparation →
// Piper VITS fine-tuning → ONNX export → model registration.
//
// Architecture:
//   - Go manages the pipeline lifecycle, progress tracking, and model registration
//   - Python scripts handle the actual ML training (PyTorch/VITS fine-tuning)
//   - Training produces a custom .onnx model that Piper loads directly
//   - Quality target: 90%+ voice similarity, regardless of training time
package training

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/tts-engine/tts-engine/internal/config"
	"github.com/tts-engine/tts-engine/internal/logging"
)

// TrainingStatus represents the current state of a training job.
type TrainingStatus string

const (
	StatusPending       TrainingStatus = "pending"
	StatusPreprocessing TrainingStatus = "preprocessing"
	StatusPreparing     TrainingStatus = "preparing_dataset"
	StatusTraining      TrainingStatus = "training"
	StatusExporting     TrainingStatus = "exporting"
	StatusValidating    TrainingStatus = "validating"
	StatusComplete      TrainingStatus = "complete"
	StatusFailed        TrainingStatus = "failed"
	StatusCancelled     TrainingStatus = "cancelled"
)

// TrainingBackendType identifies which training path to use.
type TrainingBackendType string

const (
	BackendPiper TrainingBackendType = "piper" // Piper VITS2 (en, hi, te, ml, ne)
	BackendCoqui TrainingBackendType = "coqui" // Coqui FastPitch (mr, bn, gu, ta, kn, as, or)
	BackendAuto  TrainingBackendType = "auto"  // Auto-detect from language
)

// TrainingJob represents a single voice model training job.
type TrainingJob struct {
	ID              string              `json:"id"`
	VoiceID         string              `json:"voice_id"`
	VoiceName       string              `json:"voice_name"`
	Status          TrainingStatus      `json:"status"`
	Progress        float64             `json:"progress"` // 0-100
	CurrentStep     string              `json:"current_step"`
	CurrentEpoch    int                 `json:"current_epoch"`
	TotalEpochs     int                 `json:"total_epochs"`
	TrainingLoss    float64             `json:"training_loss"`
	ValidationLoss  float64             `json:"validation_loss"`
	Similarity      float64             `json:"similarity"` // Current voice similarity %
	QualityScore    float64             `json:"quality_score"` // 0-100 from validate.py
	ETA             time.Duration       `json:"eta"`
	StartedAt       time.Time           `json:"started_at"`
	CompletedAt     *time.Time          `json:"completed_at,omitempty"`
	ErrorDetail     string              `json:"error_detail,omitempty"`
	OutputModelPath string              `json:"output_model_path,omitempty"`
	AudioPath       string              `json:"audio_path"`
	BaseModel       string              `json:"base_model"`
	TrainingBackend TrainingBackendType `json:"training_backend"` // piper or coqui
	LogLines        []string            `json:"log_lines,omitempty"` // Last N log lines
	Config          JobConfig           `json:"config"`

	// Internal
	cancelCh chan struct{} `json:"-"`
	mu       sync.RWMutex  `json:"-"`
}

// JobConfig holds per-job training configuration (can override global config).
type JobConfig struct {
	Epochs           int                 `json:"epochs"`
	BatchSize        int                 `json:"batch_size"`
	LearningRate     float64             `json:"learning_rate"`
	SampleRate       int                 `json:"sample_rate"`
	QualityTarget    float64             `json:"quality_target"`
	MaxTrainingHours float64             `json:"max_training_hours"`
	BaseModel        string              `json:"base_model"`
	Language         string              `json:"language"`          // e.g. "hi_IN", "mr_IN"
	Backend          TrainingBackendType `json:"backend"`           // piper, coqui, or auto
	Quantize         bool                `json:"quantize"`          // INT8 quantization
	UseGPU           bool                `json:"use_gpu"`
}

// ProgressCallback is called when training progress updates.
type ProgressCallback func(job *TrainingJob)

// Pipeline orchestrates the full voice training process.
type Pipeline struct {
	cfg        config.TrainingConfig
	logger     *logging.Logger
	jobs       map[string]*TrainingJob
	mu         sync.RWMutex
	callbacks  []ProgressCallback
	projectDir string
	scriptsDir string
}

// NewPipeline creates a new training pipeline.
func NewPipeline(cfg config.TrainingConfig, projectDir string, logger *logging.Logger) (*Pipeline, error) {
	scriptsDir := filepath.Join(projectDir, "scripts", "training")

	// Ensure directories exist
	dirs := []string{
		cfg.DatasetDir,
		cfg.CheckpointDir,
		cfg.CustomModelDir,
		scriptsDir,
	}
	for _, dir := range dirs {
		absDir := dir
		if !filepath.IsAbs(dir) {
			absDir = filepath.Join(projectDir, dir)
		}
		if err := os.MkdirAll(absDir, 0755); err != nil {
			return nil, fmt.Errorf("create training directory %s: %w", absDir, err)
		}
	}

	p := &Pipeline{
		cfg:        cfg,
		logger:     logger.WithComponent("training-pipeline"),
		jobs:       make(map[string]*TrainingJob),
		projectDir: projectDir,
		scriptsDir: scriptsDir,
	}

	// Load any existing job states
	p.loadJobs()

	logger.Info("training pipeline initialized",
		"epochs", cfg.Epochs,
		"batch_size", cfg.BatchSize,
		"quality_target", cfg.QualityTarget,
		"max_hours", cfg.MaxTrainingHours,
		"base_model", cfg.BaseModel,
		"gpu", cfg.UseGPU,
	)

	return p, nil
}

// OnProgress registers a callback for training progress updates.
func (p *Pipeline) OnProgress(cb ProgressCallback) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.callbacks = append(p.callbacks, cb)
}

// StartTraining initiates a new voice model training job.
func (p *Pipeline) StartTraining(voiceID, voiceName, audioPath string, overrides *JobConfig) (*TrainingJob, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	// Check if already training this voice
	for _, j := range p.jobs {
		if j.VoiceID == voiceID && (j.Status == StatusTraining || j.Status == StatusPreprocessing || j.Status == StatusPreparing) {
			return nil, fmt.Errorf("training already in progress for voice %s (job %s)", voiceID, j.ID)
		}
	}

	// Validate audio file exists
	if _, err := os.Stat(audioPath); err != nil {
		return nil, fmt.Errorf("audio file not found: %s", audioPath)
	}

	// Build job config from defaults + overrides
	jobCfg := JobConfig{
		Epochs:           p.cfg.Epochs,
		BatchSize:        p.cfg.BatchSize,
		LearningRate:     p.cfg.LearningRate,
		SampleRate:       p.cfg.SampleRate,
		QualityTarget:    p.cfg.QualityTarget,
		MaxTrainingHours: p.cfg.MaxTrainingHours,
		BaseModel:        p.cfg.BaseModel,
		UseGPU:           p.cfg.UseGPU,
	}
	if overrides != nil {
		if overrides.Epochs > 0 {
			jobCfg.Epochs = overrides.Epochs
		}
		if overrides.BatchSize > 0 {
			jobCfg.BatchSize = overrides.BatchSize
		}
		if overrides.LearningRate > 0 {
			jobCfg.LearningRate = overrides.LearningRate
		}
		if overrides.QualityTarget > 0 {
			jobCfg.QualityTarget = overrides.QualityTarget
		}
		if overrides.MaxTrainingHours > 0 {
			jobCfg.MaxTrainingHours = overrides.MaxTrainingHours
		}
		if overrides.BaseModel != "" {
			jobCfg.BaseModel = overrides.BaseModel
		}
		if overrides.Language != "" {
			jobCfg.Language = overrides.Language
		}
		if overrides.Backend != "" {
			jobCfg.Backend = overrides.Backend
		}
		jobCfg.Quantize = overrides.Quantize
		jobCfg.UseGPU = overrides.UseGPU
	}

	// Default backend to auto if not specified
	if jobCfg.Backend == "" {
		jobCfg.Backend = BackendAuto
	}

	job := &TrainingJob{
		ID:          fmt.Sprintf("train_%s_%d", voiceID, time.Now().Unix()),
		VoiceID:     voiceID,
		VoiceName:   voiceName,
		Status:      StatusPending,
		Progress:    0,
		CurrentStep: "Initializing",
		TotalEpochs: jobCfg.Epochs,
		AudioPath:   audioPath,
		BaseModel:   jobCfg.BaseModel,
		Config:      jobCfg,
		StartedAt:   time.Now(),
		cancelCh:    make(chan struct{}),
	}

	p.jobs[job.ID] = job

	// Start training in background
	go p.runTraining(job)

	p.logger.Info("training job started",
		"job_id", job.ID,
		"voice_id", voiceID,
		"audio_path", audioPath,
		"epochs", jobCfg.Epochs,
		"quality_target", jobCfg.QualityTarget,
	)

	return job, nil
}

// GetJob returns the current state of a training job.
func (p *Pipeline) GetJob(jobID string) (*TrainingJob, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()

	job, ok := p.jobs[jobID]
	if !ok {
		return nil, fmt.Errorf("training job not found: %s", jobID)
	}
	return job, nil
}

// GetJobByVoice returns the latest training job for a voice ID.
func (p *Pipeline) GetJobByVoice(voiceID string) (*TrainingJob, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()

	var latest *TrainingJob
	for _, j := range p.jobs {
		if j.VoiceID == voiceID {
			if latest == nil || j.StartedAt.After(latest.StartedAt) {
				latest = j
			}
		}
	}
	if latest == nil {
		return nil, fmt.Errorf("no training job found for voice: %s", voiceID)
	}
	return latest, nil
}

// ListJobs returns all training jobs.
func (p *Pipeline) ListJobs() []*TrainingJob {
	p.mu.RLock()
	defer p.mu.RUnlock()

	result := make([]*TrainingJob, 0, len(p.jobs))
	for _, j := range p.jobs {
		result = append(result, j)
	}
	return result
}

// CancelJob cancels a running training job.
func (p *Pipeline) CancelJob(jobID string) error {
	p.mu.RLock()
	job, ok := p.jobs[jobID]
	p.mu.RUnlock()

	if !ok {
		return fmt.Errorf("training job not found: %s", jobID)
	}

	if job.Status == StatusComplete || job.Status == StatusFailed || job.Status == StatusCancelled {
		return fmt.Errorf("job %s is already %s", jobID, job.Status)
	}

	close(job.cancelCh)
	job.mu.Lock()
	job.Status = StatusCancelled
	job.CurrentStep = "Cancelled by user"
	now := time.Now()
	job.CompletedAt = &now
	job.mu.Unlock()

	p.logger.Info("training job cancelled", "job_id", jobID)
	return nil
}

// notifyProgress sends progress updates to all registered callbacks.
func (p *Pipeline) notifyProgress(job *TrainingJob) {
	p.mu.RLock()
	cbs := make([]ProgressCallback, len(p.callbacks))
	copy(cbs, p.callbacks)
	p.mu.RUnlock()

	for _, cb := range cbs {
		cb(job)
	}
}

// updateJob safely updates a job's state and notifies callbacks.
func (p *Pipeline) updateJob(job *TrainingJob, status TrainingStatus, step string, progress float64) {
	job.mu.Lock()
	job.Status = status
	job.CurrentStep = step
	job.Progress = progress
	job.mu.Unlock()

	p.notifyProgress(job)
	p.saveJob(job)
}

// addLogLine adds a log line to the job (keeps last 200 lines).
func (p *Pipeline) addLogLine(job *TrainingJob, line string) {
	job.mu.Lock()
	job.LogLines = append(job.LogLines, fmt.Sprintf("[%s] %s", time.Now().Format("15:04:05"), line))
	if len(job.LogLines) > 200 {
		job.LogLines = job.LogLines[len(job.LogLines)-200:]
	}
	job.mu.Unlock()
}

// saveJob persists job state to disk.
func (p *Pipeline) saveJob(job *TrainingJob) {
	job.mu.RLock()
	data, err := json.MarshalIndent(job, "", "  ")
	job.mu.RUnlock()

	if err != nil {
		p.logger.Warn("failed to marshal training job", "job_id", job.ID, "error", err)
		return
	}

	dir := filepath.Join(p.projectDir, "data", "training_jobs")
	os.MkdirAll(dir, 0755)
	if err := os.WriteFile(filepath.Join(dir, job.ID+".json"), data, 0644); err != nil {
		p.logger.Warn("failed to save training job", "job_id", job.ID, "error", err)
	}
}

// loadJobs loads persisted job states.
func (p *Pipeline) loadJobs() {
	dir := filepath.Join(p.projectDir, "data", "training_jobs")
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}

	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			p.logger.Warn("failed to read job file", "file", entry.Name(), "error", err)
			continue
		}
		var job TrainingJob
		if err := json.Unmarshal(data, &job); err != nil {
			p.logger.Warn("corrupt job file skipped", "file", entry.Name(), "error", err)
			continue
		}
		job.cancelCh = make(chan struct{})
		p.jobs[job.ID] = &job
	}

	p.logger.Info("loaded existing training jobs", "count", len(p.jobs))
}
