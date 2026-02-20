// Package tts — backend_indic.go implements AI4Bharat TTS backend for Indian languages.
// Uses FastPitch + HiFi-GAN models via Python subprocess.
// Supports: mr_IN, bn_IN, gu_IN, ta_IN, kn_IN, as_IN, or_IN.
package tts

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/tts-engine/tts-engine/internal/logging"
	"github.com/tts-engine/tts-engine/internal/pool"
)

// IndicBackend implements TTSBackend using AI4Bharat models via Python.
type IndicBackend struct {
	projectRoot string
	modelDir    string
	pythonPath  string
	scriptPath  string
	logger      *logging.Logger
}

// indicVoiceRegistry maps language codes to AI4Bharat voice models.
var indicVoiceRegistry = map[string][]VoiceInfo{
	"mr_IN": {
		{ID: "mr_IN-male-medium", Name: "Marathi Male", Language: "mr_IN", Gender: "male", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
		{ID: "mr_IN-female-medium", Name: "Marathi Female", Language: "mr_IN", Gender: "female", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
	},
	"bn_IN": {
		{ID: "bn_IN-male-medium", Name: "Bengali Male", Language: "bn_IN", Gender: "male", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
		{ID: "bn_IN-female-medium", Name: "Bengali Female", Language: "bn_IN", Gender: "female", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
	},
	"gu_IN": {
		{ID: "gu_IN-male-medium", Name: "Gujarati Male", Language: "gu_IN", Gender: "male", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
		{ID: "gu_IN-female-medium", Name: "Gujarati Female", Language: "gu_IN", Gender: "female", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
	},
	"ta_IN": {
		{ID: "ta_IN-male-medium", Name: "Tamil Male", Language: "ta_IN", Gender: "male", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
		{ID: "ta_IN-female-medium", Name: "Tamil Female", Language: "ta_IN", Gender: "female", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
	},
	"kn_IN": {
		{ID: "kn_IN-male-medium", Name: "Kannada Male", Language: "kn_IN", Gender: "male", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
		{ID: "kn_IN-female-medium", Name: "Kannada Female", Language: "kn_IN", Gender: "female", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
	},
	"as_IN": {
		{ID: "as_IN-male-medium", Name: "Assamese Male", Language: "as_IN", Gender: "male", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
		{ID: "as_IN-female-medium", Name: "Assamese Female", Language: "as_IN", Gender: "female", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
	},
	"or_IN": {
		{ID: "or_IN-male-medium", Name: "Odia Male", Language: "or_IN", Gender: "male", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
		{ID: "or_IN-female-medium", Name: "Odia Female", Language: "or_IN", Gender: "female", Backend: "ai4bharat", Quality: "high", Offline: true, SizeMB: 200},
	},
}

// NewIndicBackend creates a new AI4Bharat TTS backend.
func NewIndicBackend(projectRoot string, logger *logging.Logger) *IndicBackend {
	b := &IndicBackend{
		projectRoot: projectRoot,
		modelDir:    filepath.Join(projectRoot, "models", "indic"),
		scriptPath:  filepath.Join(projectRoot, "scripts", "indic_tts.py"),
		logger:      logger.WithComponent("backend-indic"),
	}
	b.findPython()
	return b
}

func (b *IndicBackend) Name() string { return "ai4bharat" }

func (b *IndicBackend) SupportedLanguages() []string {
	return []string{"mr_IN", "bn_IN", "gu_IN", "ta_IN", "kn_IN", "as_IN", "or_IN"}
}

func (b *IndicBackend) IsAvailable() bool {
	if b.pythonPath == "" {
		return false
	}
	if _, err := os.Stat(b.scriptPath); os.IsNotExist(err) {
		return false
	}
	return true
}

func (b *IndicBackend) Close() error {
	b.logger.Info("ai4bharat backend closed")
	return nil
}

func (b *IndicBackend) ListVoices(language string) []VoiceInfo {
	var voices []VoiceInfo
	if language == "" {
		for _, vs := range indicVoiceRegistry {
			for _, v := range vs {
				v.Installed = b.isModelInstalled(v.Language)
				voices = append(voices, v)
			}
		}
	} else {
		lang := NormalizeLanguageCode(language)
		if vs, ok := indicVoiceRegistry[lang]; ok {
			for _, v := range vs {
				v.Installed = b.isModelInstalled(v.Language)
				voices = append(voices, v)
			}
		}
	}
	return voices
}

func (b *IndicBackend) Synthesize(req *BackendRequest) (*BackendResult, error) {
	if b.pythonPath == "" {
		return nil, fmt.Errorf("python not found — ai4bharat backend unavailable")
	}

	start := time.Now()

	// Extract short language code (mr_IN → mr)
	langShort := req.Language
	if idx := strings.Index(langShort, "_"); idx > 0 {
		langShort = langShort[:idx]
	}

	// Determine gender from voice ID
	gender := "male"
	if strings.Contains(req.VoiceID, "female") {
		gender = "female"
	}

	// Create temp output file
	outFile := filepath.Join(os.TempDir(), fmt.Sprintf("indic_%s_%d.wav", req.RequestID, time.Now().UnixNano()))
	defer os.Remove(outFile)

	// Build Python command
	speed := req.Speed
	if speed <= 0 {
		speed = 1.0
	}

	args := []string{
		b.scriptPath,
		"--language", langShort,
		"--gender", gender,
		"--speed", fmt.Sprintf("%.2f", speed),
		"--output", outFile,
		"--model_dir", b.modelDir,
	}

	b.logger.Info("indic synthesize",
		"language", req.Language, "gender", gender,
		"text_len", len(req.Text), "speed", speed,
		"request_id", req.RequestID)

	cmd := exec.Command(b.pythonPath, args...)
	cmd.Stdin = strings.NewReader(req.Text)
	cmd.Dir = b.projectRoot

	output, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("ai4bharat synthesis failed: %w\noutput: %s", err, string(output))
	}

	// Read WAV output
	samples, _, err := pool.ReadWAVFile(outFile)
	if err != nil {
		return nil, fmt.Errorf("failed to read indic output: %w", err)
	}

	// AI4Bharat models typically output at 22050 Hz
	sampleRate := 22050

	// Try reading from output metadata
	if metaOutput := strings.TrimSpace(string(output)); metaOutput != "" {
		var meta struct {
			SampleRate int `json:"sample_rate"`
		}
		if json.Unmarshal([]byte(metaOutput), &meta) == nil && meta.SampleRate > 0 {
			sampleRate = meta.SampleRate
		}
	}

	duration := time.Since(start)

	voiceUsed := req.VoiceID
	if voiceUsed == "" {
		voiceUsed = fmt.Sprintf("%s-%s-medium", req.Language, gender)
	}

	b.logger.Info("indic synthesis complete",
		"language", req.Language, "duration_ms", duration.Milliseconds(),
		"samples", len(samples), "request_id", req.RequestID)

	return &BackendResult{
		Samples:    samples,
		SampleRate: sampleRate,
		Duration:   duration,
		Backend:    "ai4bharat",
		VoiceUsed:  voiceUsed,
	}, nil
}

func (b *IndicBackend) isModelInstalled(language string) bool {
	langDir := filepath.Join(b.modelDir, language)
	if _, err := os.Stat(langDir); err == nil {
		return true
	}
	return false
}

func (b *IndicBackend) findPython() {
	for _, name := range []string{"python3", "python", "python3.10", "python3.11", "python3.12"} {
		if path, err := exec.LookPath(name); err == nil {
			b.pythonPath = path
			b.logger.Info("found python for indic backend", "path", path)
			return
		}
	}
	b.logger.Warn("python not found — ai4bharat backend unavailable")
}
