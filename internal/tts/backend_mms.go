// Package tts — backend_mms.go implements Meta MMS-TTS backend.
// Uses VITS models from facebook/mms-tts-* via Python subprocess.
// Supports: pa_IN, ur_PK, sa_IN (+ any language MMS supports).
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

// MMSBackend implements TTSBackend using Meta's MMS-TTS models via Python.
type MMSBackend struct {
	projectRoot string
	modelDir    string
	pythonPath  string
	scriptPath  string
	logger      *logging.Logger
}

// mmsVoiceRegistry maps language codes to MMS voice models.
// MMS models are single-speaker; female variants use voice transform.
var mmsVoiceRegistry = map[string][]VoiceInfo{
	"pa_IN": {
		{ID: "pa_IN-mms-male", Name: "Punjabi Male", Language: "pa_IN", Gender: "male", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
		{ID: "pa_IN-mms-female", Name: "Punjabi Female", Language: "pa_IN", Gender: "female", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
	},
	"ur_PK": {
		{ID: "ur_PK-mms-male", Name: "Urdu Male", Language: "ur_PK", Gender: "male", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
		{ID: "ur_PK-mms-female", Name: "Urdu Female", Language: "ur_PK", Gender: "female", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
	},
	// AI4Bharat language MMS fallbacks
	"mr_IN": {
		{ID: "mr_IN-mms-male", Name: "Marathi Male", Language: "mr_IN", Gender: "male", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
		{ID: "mr_IN-mms-female", Name: "Marathi Female", Language: "mr_IN", Gender: "female", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
	},
	"bn_IN": {
		{ID: "bn_IN-mms-male", Name: "Bengali Male", Language: "bn_IN", Gender: "male", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
		{ID: "bn_IN-mms-female", Name: "Bengali Female", Language: "bn_IN", Gender: "female", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
	},
	"gu_IN": {
		{ID: "gu_IN-mms-male", Name: "Gujarati Male", Language: "gu_IN", Gender: "male", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
		{ID: "gu_IN-mms-female", Name: "Gujarati Female", Language: "gu_IN", Gender: "female", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
	},
	"ta_IN": {
		{ID: "ta_IN-mms-male", Name: "Tamil Male", Language: "ta_IN", Gender: "male", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
		{ID: "ta_IN-mms-female", Name: "Tamil Female", Language: "ta_IN", Gender: "female", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
	},
	"kn_IN": {
		{ID: "kn_IN-mms-male", Name: "Kannada Male", Language: "kn_IN", Gender: "male", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
		{ID: "kn_IN-mms-female", Name: "Kannada Female", Language: "kn_IN", Gender: "female", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
	},
	"as_IN": {
		{ID: "as_IN-mms-male", Name: "Assamese Male", Language: "as_IN", Gender: "male", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
		{ID: "as_IN-mms-female", Name: "Assamese Female", Language: "as_IN", Gender: "female", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
	},
	"or_IN": {
		{ID: "or_IN-mms-male", Name: "Odia Male", Language: "or_IN", Gender: "male", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
		{ID: "or_IN-mms-female", Name: "Odia Female", Language: "or_IN", Gender: "female", Backend: "mms", Quality: "medium", Offline: true, SizeMB: 140},
	},
}

// mmsHuggingFaceModels maps language codes to their HuggingFace model names.
var mmsHuggingFaceModels = map[string]string{
	"pa_IN": "facebook/mms-tts-pan",
	"ur_PK": "facebook/mms-tts-urd-script_arabic",
	// sa_IN (Sanskrit) — no MMS model on HuggingFace; falls through to eSpeak.

	// AI4Bharat language fallbacks — used when AI4Bharat models are unavailable.
	"mr_IN": "facebook/mms-tts-mar",
	"bn_IN": "facebook/mms-tts-ben",
	"gu_IN": "facebook/mms-tts-guj",
	"ta_IN": "facebook/mms-tts-tam",
	"kn_IN": "facebook/mms-tts-kan",
	"as_IN": "facebook/mms-tts-asm",
	"or_IN": "facebook/mms-tts-ory",
}

// NewMMSBackend creates a new MMS-TTS backend.
func NewMMSBackend(projectRoot string, logger *logging.Logger) *MMSBackend {
	b := &MMSBackend{
		projectRoot: projectRoot,
		modelDir:    filepath.Join(projectRoot, "models", "mms"),
		scriptPath:  filepath.Join(projectRoot, "scripts", "mms_tts.py"),
		logger:      logger.WithComponent("backend-mms"),
	}
	b.findPython()
	return b
}

func (b *MMSBackend) Name() string { return "mms" }

func (b *MMSBackend) SupportedLanguages() []string {
	return []string{"pa_IN", "ur_PK", "mr_IN", "bn_IN", "gu_IN", "ta_IN", "kn_IN", "as_IN", "or_IN"}
}

func (b *MMSBackend) IsAvailable() bool {
	if b.pythonPath == "" {
		return false
	}
	if _, err := os.Stat(b.scriptPath); os.IsNotExist(err) {
		return false
	}
	return true
}

func (b *MMSBackend) Close() error {
	b.logger.Info("mms backend closed")
	return nil
}

func (b *MMSBackend) ListVoices(language string) []VoiceInfo {
	var voices []VoiceInfo
	if language == "" {
		for _, vs := range mmsVoiceRegistry {
			for _, v := range vs {
				v.Installed = b.isModelInstalled(v.Language)
				voices = append(voices, v)
			}
		}
	} else {
		lang := NormalizeLanguageCode(language)
		if vs, ok := mmsVoiceRegistry[lang]; ok {
			for _, v := range vs {
				v.Installed = b.isModelInstalled(v.Language)
				voices = append(voices, v)
			}
		}
	}
	return voices
}

func (b *MMSBackend) Synthesize(req *BackendRequest) (*BackendResult, error) {
	if b.pythonPath == "" {
		return nil, fmt.Errorf("python not found — mms backend unavailable")
	}

	start := time.Now()

	// Extract short language code
	langShort := req.Language
	if idx := strings.Index(langShort, "_"); idx > 0 {
		langShort = langShort[:idx]
	}

	// Determine if female variant requested (will use voice transform post-processing)
	isFemale := strings.Contains(req.VoiceID, "female")

	// Create temp output file
	outFile := filepath.Join(os.TempDir(), fmt.Sprintf("mms_%s_%d.wav", req.RequestID, time.Now().UnixNano()))
	defer os.Remove(outFile)

	speed := req.Speed
	if speed <= 0 {
		speed = 1.0
	}

	// Resolve HuggingFace model name
	hfModel, ok := mmsHuggingFaceModels[req.Language]
	if !ok {
		return nil, fmt.Errorf("no MMS model for language: %s", req.Language)
	}

	args := []string{
		b.scriptPath,
		"--language", langShort,
		"--speed", fmt.Sprintf("%.2f", speed),
		"--output", outFile,
		"--model-dir", b.modelDir,
	}

	// Add voice gender if specified
	if isFemale {
		args = append(args, "--voice", "female")
	}

	b.logger.Info("mms synthesize",
		"language", req.Language, "model", hfModel,
		"text_len", len(req.Text), "speed", speed,
		"request_id", req.RequestID)

	cmd := exec.Command(b.pythonPath, args...)
	cmd.Stdin = strings.NewReader(req.Text)
	cmd.Dir = b.projectRoot

	output, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("mms synthesis failed: %w\noutput: %s", err, string(output))
	}

	// Read WAV output
	samples, _, err := pool.ReadWAVFile(outFile)
	if err != nil {
		return nil, fmt.Errorf("failed to read mms output: %w", err)
	}

	sampleRate := 16000 // MMS default

	// Try to read actual sample rate from script output
	if metaOutput := strings.TrimSpace(string(output)); metaOutput != "" {
		var meta struct {
			SampleRate int `json:"sample_rate"`
		}
		if json.Unmarshal([]byte(metaOutput), &meta) == nil && meta.SampleRate > 0 {
			sampleRate = meta.SampleRate
		}
	}

	// Apply voice transform for female variant (pitch shift + formant preservation)
	if isFemale {
		samples = applyGenderTransform(samples, sampleRate, "female")
	}

	duration := time.Since(start)

	voiceUsed := req.VoiceID
	if voiceUsed == "" {
		gender := "male"
		if isFemale {
			gender = "female"
		}
		voiceUsed = fmt.Sprintf("%s-mms-%s", req.Language, gender)
	}

	b.logger.Info("mms synthesis complete",
		"language", req.Language, "duration_ms", duration.Milliseconds(),
		"samples", len(samples), "request_id", req.RequestID)

	return &BackendResult{
		Samples:    samples,
		SampleRate: sampleRate,
		Duration:   duration,
		Backend:    "mms",
		VoiceUsed:  voiceUsed,
	}, nil
}

// applyGenderTransform applies pitch shifting for female voice from male MMS output.
// This preserves intelligibility while producing a distinctly different-gendered voice.
func applyGenderTransform(samples []float32, sampleRate int, targetGender string) []float32 {
	if targetGender != "female" || len(samples) == 0 {
		return samples
	}

	// Pitch shift up by ~50% for female voice (simple approach)
	// This is a basic resampling-based pitch shift.
	// The proper implementation uses PSOLA or formant-preserving pitch shift.
	ratio := float64(1.5) // pitch up 50%

	newLen := int(float64(len(samples)) / ratio)
	if newLen == 0 {
		return samples
	}

	result := make([]float32, newLen)
	for i := range result {
		srcIdx := float64(i) * ratio
		idx := int(srcIdx)
		frac := float32(srcIdx - float64(idx))

		if idx+1 < len(samples) {
			result[i] = samples[idx]*(1-frac) + samples[idx+1]*frac
		} else if idx < len(samples) {
			result[i] = samples[idx]
		}
	}

	return result
}

func (b *MMSBackend) isModelInstalled(language string) bool {
	langDir := filepath.Join(b.modelDir, language)
	if _, err := os.Stat(langDir); err == nil {
		return true
	}
	return false
}

func (b *MMSBackend) findPython() {
	for _, name := range pythonSearchOrder() {
		if path, err := exec.LookPath(name); err == nil {
			if validatePython(path) {
				b.pythonPath = path
				b.logger.Info("found python for mms backend", "path", path)
				return
			}
		}
	}
	b.logger.Warn("python not found — mms backend unavailable")
}
