// Package tts — model_manager.go handles model discovery, download, and lifecycle.
// Manages the model registry, checks for installed models, and provides
// download functionality for additional voices and backends.
package tts

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/tts-engine/tts-engine/internal/logging"
)

// ModelManager manages TTS model lifecycle.
type ModelManager struct {
	projectRoot  string
	modelsDir    string
	registry     *ModelRegistry
	downloads    map[string]*DownloadStatus
	mu           sync.RWMutex
	logger       *logging.Logger
}

// ModelRegistry holds metadata about all available models.
type ModelRegistry struct {
	Version  string         `json:"version"`
	Updated  string         `json:"updated"`
	Models   []ModelEntry   `json:"models"`
}

// ModelEntry represents a single model in the registry.
type ModelEntry struct {
	ID          string   `json:"id"`
	Name        string   `json:"name"`
	Backend     string   `json:"backend"`     // piper, ai4bharat, mms
	Language    string   `json:"language"`
	Languages   []string `json:"languages,omitempty"` // for multilingual models
	Gender      string   `json:"gender"`
	Quality     string   `json:"quality"`      // low, medium, high
	SizeMB      int      `json:"size_mb"`
	SampleRate  int      `json:"sample_rate"`
	DownloadURL string   `json:"download_url,omitempty"`
	Checksum    string   `json:"checksum,omitempty"`
	Files       []string `json:"files,omitempty"`
	Installed   bool     `json:"installed"`
}

// DownloadStatus tracks the progress of a model download.
type DownloadStatus struct {
	ModelID     string    `json:"model_id"`
	Status      string    `json:"status"` // downloading, extracting, complete, error
	Progress    float64   `json:"progress"`
	BytesTotal  int64     `json:"bytes_total"`
	BytesDone   int64     `json:"bytes_done"`
	Error       string    `json:"error,omitempty"`
	StartedAt   time.Time `json:"started_at"`
	CompletedAt time.Time `json:"completed_at,omitempty"`
}

// NewModelManager creates a model manager with the given project root.
func NewModelManager(projectRoot string, logger *logging.Logger) *ModelManager {
	mm := &ModelManager{
		projectRoot: projectRoot,
		modelsDir:   filepath.Join(projectRoot, "models"),
		downloads:   make(map[string]*DownloadStatus),
		logger:      logger.WithComponent("model-manager"),
	}
	mm.loadRegistry()
	return mm
}

// loadRegistry loads the model registry from disk.
func (mm *ModelManager) loadRegistry() {
	registryPath := filepath.Join(mm.modelsDir, "registry.json")
	data, err := os.ReadFile(registryPath)
	if err != nil {
		mm.logger.Warn("model registry not found, using defaults", "path", registryPath)
		mm.registry = mm.defaultRegistry()
		return
	}

	var reg ModelRegistry
	if err := json.Unmarshal(data, &reg); err != nil {
		mm.logger.Error("failed to parse model registry", "error", err)
		mm.registry = mm.defaultRegistry()
		return
	}

	mm.registry = &reg
	mm.refreshInstallStatus()
	mm.logger.Info("loaded model registry", "models", len(reg.Models), "version", reg.Version)
}

// defaultRegistry returns a built-in registry when registry.json is absent.
func (mm *ModelManager) defaultRegistry() *ModelRegistry {
	reg := &ModelRegistry{
		Version: "1.0.0",
		Updated: time.Now().Format(time.RFC3339),
		Models:  make([]ModelEntry, 0),
	}

	// Add Piper models that we know about
	piperModels := []ModelEntry{
		{ID: "en_US-lessac-medium", Name: "Lessac (US English)", Backend: "piper", Language: "en_US", Gender: "female", Quality: "high", SizeMB: 75, SampleRate: 22050},
		{ID: "en_US-ryan-medium", Name: "Ryan (US English)", Backend: "piper", Language: "en_US", Gender: "male", Quality: "high", SizeMB: 75, SampleRate: 22050},
		{ID: "en_GB-alan-medium", Name: "Alan (British)", Backend: "piper", Language: "en_GB", Gender: "male", Quality: "medium", SizeMB: 75, SampleRate: 22050},
		{ID: "en_GB-alba-medium", Name: "Alba (British)", Backend: "piper", Language: "en_GB", Gender: "female", Quality: "medium", SizeMB: 75, SampleRate: 22050},
		{ID: "en_IN-cmu_indic-medium", Name: "CMU Indic (Indian English)", Backend: "piper", Language: "en_IN", Gender: "female", Quality: "medium", SizeMB: 75, SampleRate: 22050},
		{ID: "hi_IN-pratham-medium", Name: "Pratham (Hindi)", Backend: "piper", Language: "hi_IN", Gender: "male", Quality: "medium", SizeMB: 75, SampleRate: 22050},
	}
	reg.Models = append(reg.Models, piperModels...)

	mm.refreshInstallStatusForRegistry(reg)
	return reg
}

// refreshInstallStatus checks which models are actually installed on disk.
func (mm *ModelManager) refreshInstallStatus() {
	if mm.registry == nil {
		return
	}
	mm.refreshInstallStatusForRegistry(mm.registry)
}

func (mm *ModelManager) refreshInstallStatusForRegistry(reg *ModelRegistry) {
	for i := range reg.Models {
		model := &reg.Models[i]
		model.Installed = mm.isModelOnDisk(model)
	}
}

// isModelOnDisk checks if a model's files exist.
func (mm *ModelManager) isModelOnDisk(model *ModelEntry) bool {
	switch model.Backend {
	case "piper":
		// Check for .onnx file in models/voices/ or models/custom/
		onnxPath := filepath.Join(mm.modelsDir, "voices", model.ID+".onnx")
		if _, err := os.Stat(onnxPath); err == nil {
			return true
		}
		customPath := filepath.Join(mm.modelsDir, "custom", model.ID+".voice")
		if _, err := os.Stat(customPath); err == nil {
			return true
		}
		return false

	case "ai4bharat":
		langDir := filepath.Join(mm.modelsDir, "indic", model.Language)
		_, err := os.Stat(langDir)
		return err == nil

	case "mms":
		langDir := filepath.Join(mm.modelsDir, "mms", model.Language)
		_, err := os.Stat(langDir)
		return err == nil

	default:
		return false
	}
}

// ListModels returns all models, optionally filtered by language or backend.
func (mm *ModelManager) ListModels(language string, backend string) []ModelEntry {
	mm.mu.RLock()
	defer mm.mu.RUnlock()

	mm.refreshInstallStatus()

	var results []ModelEntry
	for _, m := range mm.registry.Models {
		if language != "" && m.Language != NormalizeLanguageCode(language) {
			continue
		}
		if backend != "" && m.Backend != backend {
			continue
		}
		results = append(results, m)
	}
	return results
}

// GetModel returns details about a specific model.
func (mm *ModelManager) GetModel(modelID string) (*ModelEntry, error) {
	mm.mu.RLock()
	defer mm.mu.RUnlock()

	for _, m := range mm.registry.Models {
		if m.ID == modelID {
			m.Installed = mm.isModelOnDisk(&m)
			return &m, nil
		}
	}
	return nil, fmt.Errorf("model not found: %s", modelID)
}

// DownloadModel initiates a model download in the background.
func (mm *ModelManager) DownloadModel(modelID string) (*DownloadStatus, error) {
	mm.mu.Lock()

	// Check if already downloading
	if status, exists := mm.downloads[modelID]; exists && status.Status == "downloading" {
		mm.mu.Unlock()
		return status, nil
	}

	// Find the model
	var model *ModelEntry
	for i := range mm.registry.Models {
		if mm.registry.Models[i].ID == modelID {
			model = &mm.registry.Models[i]
			break
		}
	}
	if model == nil {
		mm.mu.Unlock()
		return nil, fmt.Errorf("model not found: %s", modelID)
	}

	if model.DownloadURL == "" {
		mm.mu.Unlock()
		return nil, fmt.Errorf("no download URL for model: %s", modelID)
	}

	status := &DownloadStatus{
		ModelID:   modelID,
		Status:    "downloading",
		StartedAt: time.Now(),
	}
	mm.downloads[modelID] = status
	mm.mu.Unlock()

	// Start download in background
	go mm.performDownload(model, status)

	return status, nil
}

// GetDownloadStatus returns the status of a model download.
func (mm *ModelManager) GetDownloadStatus(modelID string) (*DownloadStatus, error) {
	mm.mu.RLock()
	defer mm.mu.RUnlock()

	status, exists := mm.downloads[modelID]
	if !exists {
		return nil, fmt.Errorf("no download in progress for: %s", modelID)
	}
	return status, nil
}

// performDownload handles the actual HTTP download and extraction.
func (mm *ModelManager) performDownload(model *ModelEntry, status *DownloadStatus) {
	mm.logger.Info("starting model download", "model", model.ID, "url", model.DownloadURL)

	resp, err := http.Get(model.DownloadURL)
	if err != nil {
		mm.setDownloadError(status, fmt.Sprintf("download request failed: %v", err))
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		mm.setDownloadError(status, fmt.Sprintf("download returned status %d", resp.StatusCode))
		return
	}

	status.BytesTotal = resp.ContentLength

	// Determine destination path
	destDir := mm.modelsDir
	switch model.Backend {
	case "piper":
		destDir = filepath.Join(mm.modelsDir, "voices")
	case "ai4bharat":
		destDir = filepath.Join(mm.modelsDir, "indic", model.Language)
	case "mms":
		destDir = filepath.Join(mm.modelsDir, "mms", model.Language)
	}

	if err := os.MkdirAll(destDir, 0755); err != nil {
		mm.setDownloadError(status, fmt.Sprintf("failed to create directory: %v", err))
		return
	}

	// Determine output filename
	filename := model.ID
	if model.Backend == "piper" {
		filename += ".onnx"
	}
	destPath := filepath.Join(destDir, filename)

	outFile, err := os.Create(destPath)
	if err != nil {
		mm.setDownloadError(status, fmt.Sprintf("failed to create file: %v", err))
		return
	}
	defer outFile.Close()

	// Copy with progress tracking
	buf := make([]byte, 32*1024)
	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			if _, writeErr := outFile.Write(buf[:n]); writeErr != nil {
				mm.setDownloadError(status, fmt.Sprintf("write error: %v", writeErr))
				return
			}
			mm.mu.Lock()
			status.BytesDone += int64(n)
			if status.BytesTotal > 0 {
				status.Progress = float64(status.BytesDone) / float64(status.BytesTotal) * 100
			}
			mm.mu.Unlock()
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			mm.setDownloadError(status, fmt.Sprintf("read error: %v", readErr))
			return
		}
	}

	// Mark complete
	mm.mu.Lock()
	status.Status = "complete"
	status.Progress = 100
	status.CompletedAt = time.Now()
	mm.mu.Unlock()

	mm.refreshInstallStatus()

	mm.logger.Info("model download complete",
		"model", model.ID,
		"size_bytes", status.BytesDone,
		"duration_s", time.Since(status.StartedAt).Seconds())
}

func (mm *ModelManager) setDownloadError(status *DownloadStatus, errMsg string) {
	mm.mu.Lock()
	status.Status = "error"
	status.Error = errMsg
	mm.mu.Unlock()
	mm.logger.Error("model download failed", "model", status.ModelID, "error", errMsg)
}

// InstalledModelsForBackend returns IDs of installed models for a backend.
func (mm *ModelManager) InstalledModelsForBackend(backendName string) []string {
	mm.mu.RLock()
	defer mm.mu.RUnlock()

	var ids []string
	for _, m := range mm.registry.Models {
		if m.Backend == backendName && mm.isModelOnDisk(&m) {
			ids = append(ids, m.ID)
		}
	}
	return ids
}

// ModelsDir returns the base models directory path.
func (mm *ModelManager) ModelsDir() string {
	return mm.modelsDir
}

// ScanInstalledModels finds models on disk that aren't in the registry
// and adds them. This handles manually placed model files.
func (mm *ModelManager) ScanInstalledModels() {
	mm.mu.Lock()
	defer mm.mu.Unlock()

	// Scan Piper voices directory
	voicesDir := filepath.Join(mm.modelsDir, "voices")
	if entries, err := os.ReadDir(voicesDir); err == nil {
		for _, e := range entries {
			if strings.HasSuffix(e.Name(), ".onnx") {
				modelID := strings.TrimSuffix(e.Name(), ".onnx")
				if !mm.hasModel(modelID) {
					// Detect language from filename pattern
					lang := detectLanguageFromFilename(modelID)
					mm.registry.Models = append(mm.registry.Models, ModelEntry{
						ID:        modelID,
						Name:      modelID,
						Backend:   "piper",
						Language:  lang,
						Quality:   "medium",
						Installed: true,
					})
					mm.logger.Info("discovered installed model", "id", modelID, "language", lang)
				}
			}
		}
	}

	// Scan custom voices directory
	customDir := filepath.Join(mm.modelsDir, "custom")
	if entries, err := os.ReadDir(customDir); err == nil {
		for _, e := range entries {
			if strings.HasSuffix(e.Name(), ".voice") && !strings.HasSuffix(e.Name(), ".voice.json") {
				modelID := strings.TrimSuffix(e.Name(), ".voice")
				if !mm.hasModel("custom-"+modelID) {
					mm.registry.Models = append(mm.registry.Models, ModelEntry{
						ID:        "custom-" + modelID,
						Name:      modelID + " (Custom)",
						Backend:   "piper",
						Language:  "en_US",
						Quality:   "custom",
						Installed: true,
					})
					mm.logger.Info("discovered custom voice", "id", modelID)
				}
			}
		}
	}
}

func (mm *ModelManager) hasModel(modelID string) bool {
	for _, m := range mm.registry.Models {
		if m.ID == modelID {
			return true
		}
	}
	return false
}

// detectLanguageFromFilename extracts language code from Piper model filenames.
// Pattern: {language}-{name}-{quality}.onnx e.g. "en_US-lessac-medium.onnx"
func detectLanguageFromFilename(filename string) string {
	parts := strings.SplitN(filename, "-", 2)
	if len(parts) >= 1 {
		lang := parts[0]
		if _, ok := espeakLanguageMap[lang]; ok {
			return lang
		}
	}
	return "en_US" // default fallback
}
