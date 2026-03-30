// Package tts — backend_piper.go implements the Piper TTS backend.
// Piper uses VITS2/ONNX models invoked via the piper binary (subprocess).
// Supports: en_US, en_GB, en_IN, hi_IN, te_IN, ml_IN, ne_NP.
package tts

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/tts-engine/tts-engine/internal/logging"
	"github.com/tts-engine/tts-engine/internal/pool"
)

// PiperBackend implements TTSBackend using the Piper TTS binary.
type PiperBackend struct {
	piperPath   string
	modelDir    string
	projectRoot string
	logger      *logging.Logger
}

// piperVoiceRegistry maps language codes to available Piper voice models.
var piperVoiceRegistry = map[string][]VoiceInfo{
	"en_US": {
		{ID: "en_US-lessac-medium", Name: "Lessac", Language: "en_US", Gender: "female", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "en_US-ryan-medium", Name: "Ryan", Language: "en_US", Gender: "male", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "en_US-amy-medium", Name: "Amy", Language: "en_US", Gender: "female", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "en_US-joe-medium", Name: "Joe", Language: "en_US", Gender: "male", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
	},
	"en_GB": {
		{ID: "en_GB-alba-medium", Name: "Alba", Language: "en_GB", Gender: "female", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "en_GB-cori-medium", Name: "Cori", Language: "en_GB", Gender: "female", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "en_GB-jenny_dioco-medium", Name: "Jenny", Language: "en_GB", Gender: "female", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "en_GB-alan-medium", Name: "Alan", Language: "en_GB", Gender: "male", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "en_GB-northern_english_male-medium", Name: "Northern Male", Language: "en_GB", Gender: "male", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "en_GB-semaine-medium", Name: "Semaine", Language: "en_GB", Gender: "male", Backend: "piper", Quality: "medium", Offline: true, SizeMB: 63},
	},
	"en_IN": {
		{ID: "en_US-kusal-medium", Name: "Kusal (Indian)", Language: "en_IN", Gender: "male", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
	},
	"hi_IN": {
		{ID: "hi_IN-pratham-medium", Name: "Pratham", Language: "hi_IN", Gender: "male", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "hi_IN-priyamvada-medium", Name: "Priyamvada", Language: "hi_IN", Gender: "female", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "hi_IN-rohan-medium", Name: "Rohan", Language: "hi_IN", Gender: "male", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
	},
	"te_IN": {
		{ID: "te_IN-maya-medium", Name: "Maya", Language: "te_IN", Gender: "female", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "te_IN-venkatesh-medium", Name: "Venkatesh", Language: "te_IN", Gender: "male", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
	},
	"ml_IN": {
		{ID: "ml_IN-arjun-medium", Name: "Arjun", Language: "ml_IN", Gender: "male", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
		{ID: "ml_IN-meera-medium", Name: "Meera", Language: "ml_IN", Gender: "female", Backend: "piper", Quality: "high", Offline: true, SizeMB: 63},
	},
	"ne_NP": {
		{ID: "ne_NP-google-medium", Name: "Google Nepali", Language: "ne_NP", Gender: "female", Backend: "piper", Quality: "medium", Offline: true, SizeMB: 63},
		{ID: "ne_NP-chitwan-medium", Name: "Chitwan", Language: "ne_NP", Gender: "male", Backend: "piper", Quality: "medium", Offline: true, SizeMB: 63},
	},
}

// NewPiperBackend creates a new Piper TTS backend.
func NewPiperBackend(projectRoot string, logger *logging.Logger) *PiperBackend {
	b := &PiperBackend{
		projectRoot: projectRoot,
		modelDir:    filepath.Join(projectRoot, "models"),
		logger:      logger.WithComponent("backend-piper"),
	}
	b.findPiperBinary()
	return b
}

// Name returns "piper".
func (b *PiperBackend) Name() string { return "piper" }

// SupportedLanguages returns languages this backend handles.
func (b *PiperBackend) SupportedLanguages() []string {
	return []string{"en_US", "en_GB", "en_IN", "hi_IN", "te_IN", "ml_IN", "ne_NP"}
}

// IsAvailable checks if the Piper binary is found.
func (b *PiperBackend) IsAvailable() bool {
	return b.piperPath != ""
}

// Close releases resources.
func (b *PiperBackend) Close() error {
	b.logger.Info("piper backend closed")
	return nil
}

// ListVoices returns available voices, optionally filtered by language.
func (b *PiperBackend) ListVoices(language string) []VoiceInfo {
	var voices []VoiceInfo
	if language == "" {
		for _, vs := range piperVoiceRegistry {
			for _, v := range vs {
				v.Installed = b.isModelInstalled(v.ID)
				voices = append(voices, v)
			}
		}
	} else {
		lang := NormalizeLanguageCode(language)
		if vs, ok := piperVoiceRegistry[lang]; ok {
			for _, v := range vs {
				v.Installed = b.isModelInstalled(v.ID)
				voices = append(voices, v)
			}
		}
	}
	return voices
}

// Synthesize generates audio using Piper.
func (b *PiperBackend) Synthesize(req *BackendRequest) (*BackendResult, error) {
	if b.piperPath == "" {
		return nil, fmt.Errorf("piper binary not found — offline TTS unavailable")
	}

	start := time.Now()

	// Resolve voice model
	voiceModel := req.VoiceID
	// Validate that VoiceID is actually a Piper model (not an ai4bharat/mms voice ID)
	if voiceModel != "" && b.resolveModelPath(voiceModel) == "" {
		// Non-Piper voice ID (e.g. "ai4b-bn-female", "pa_IN-mms-male")
		// Fall through to language-based lookup
		voiceModel = ""
	}
	if voiceModel == "" {
		voiceModel = b.defaultVoiceForLanguage(req.Language)
	}
	if voiceModel == "" {
		return nil, fmt.Errorf("no piper voice available for language: %s", req.Language)
	}

	// Find model file
	modelPath := b.resolveModelPath(voiceModel)
	if modelPath == "" {
		return nil, fmt.Errorf("piper model file not found: %s", voiceModel)
	}

	// Create temp output file
	tmpDir := os.TempDir()
	outFile := filepath.Join(tmpDir, fmt.Sprintf("piper_%s_%d.wav", req.RequestID, time.Now().UnixNano()))
	defer os.Remove(outFile)

	// Build Piper command args
	args := []string{
		"--model", modelPath,
		"--output_file", outFile,
	}

	// Speed → length_scale conversion: length_scale = 1.0 / speed
	speed := req.Speed
	if speed <= 0 {
		speed = 1.0
	}
	lengthScale := 1.0 / speed

	// Apply emotion-based overrides
	noiseScale := 0.667
	noiseW := 0.8
	sentenceSilence := 0.3

	if req.EmotionLabel != "" {
		if ep, ok := emotionToPiperArgs[req.EmotionLabel]; ok {
			// Emotion's length_scale is the base; user speed modifies it
			lengthScale = ep.LengthScale / speed
			noiseScale = ep.NoiseScale
			noiseW = ep.NoiseW
			sentenceSilence = ep.SentenceSilence
		}
	}

	// Allow direct overrides
	if req.NoiseScale > 0 {
		noiseScale = req.NoiseScale
	}
	if req.NoiseW > 0 {
		noiseW = req.NoiseW
	}
	if req.SentenceSilence > 0 {
		sentenceSilence = req.SentenceSilence
	}

	args = append(args,
		"--length_scale", fmt.Sprintf("%.3f", lengthScale),
		"--noise_scale", fmt.Sprintf("%.3f", noiseScale),
		"--noise_w", fmt.Sprintf("%.3f", noiseW),
		"--sentence_silence", fmt.Sprintf("%.2f", sentenceSilence),
	)

	b.logger.Info("piper synthesize",
		"model", voiceModel, "language", req.Language,
		"text_len", len(req.Text), "speed", speed,
		"length_scale", lengthScale, "request_id", req.RequestID)

	// Execute Piper: text from stdin → WAV to output_file
	cmd := exec.Command(b.piperPath, args...)
	cmd.Stdin = strings.NewReader(req.Text)
	cmd.Dir = filepath.Dir(b.piperPath) // for espeak-ng-data

	output, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("piper synthesis failed: %w\noutput: %s", err, string(output))
	}

	// Read sample rate from model config
	sampleRate := b.getModelSampleRate(voiceModel)
	if sampleRate == 0 {
		sampleRate = 22050
	}

	// Read WAV and extract PCM samples
	samples, _, err := pool.ReadWAVFile(outFile)
	if err != nil {
		return nil, fmt.Errorf("failed to read piper output: %w", err)
	}

	duration := time.Since(start)

	b.logger.Info("piper synthesis complete",
		"model", voiceModel, "duration_ms", duration.Milliseconds(),
		"samples", len(samples), "sample_rate", sampleRate,
		"request_id", req.RequestID)

	return &BackendResult{
		Samples:    samples,
		SampleRate: sampleRate,
		Duration:   duration,
		Backend:    "piper",
		VoiceUsed:  voiceModel,
	}, nil
}

// defaultVoiceForLanguage returns the default voice model for a language.
func (b *PiperBackend) defaultVoiceForLanguage(lang string) string {
	// Use the first voice in the registry for this language
	voices, ok := piperVoiceRegistry[lang]
	if ok {
		// Prefer installed voice
		for _, v := range voices {
			if b.isModelInstalled(v.ID) {
				return v.ID
			}
		}
	}

	// Language family fallback: try related language with installed models
	fallbackLangs := map[string][]string{
		"en_GB": {"en_US"},
		"en_IN": {"en_US"},
		"ml_IN": {"te_IN"}, // Malayalam → Telugu (Dravidian family)
		"ta_IN": {"te_IN"}, // Tamil → Telugu (Dravidian family)
		"kn_IN": {"te_IN"}, // Kannada → Telugu (Dravidian family)
		"mr_IN": {"hi_IN"}, // Marathi → Hindi (Devanagari)
		"bn_IN": {"hi_IN"}, // Bengali → Hindi
		"gu_IN": {"hi_IN"}, // Gujarati → Hindi
		"pa_IN": {"hi_IN"}, // Punjabi → Hindi
		"ur_PK": {"hi_IN"}, // Urdu → Hindi
		"sa_IN": {"hi_IN"}, // Sanskrit → Hindi
		"as_IN": {"hi_IN"}, // Assamese → Hindi
		"or_IN": {"hi_IN"}, // Odia → Hindi
	}
	if fallbacks, ok := fallbackLangs[lang]; ok {
		for _, fbLang := range fallbacks {
			if fbVoices, ok := piperVoiceRegistry[fbLang]; ok {
				for _, v := range fbVoices {
					if b.isModelInstalled(v.ID) {
						b.logger.Info("using fallback voice for language",
							"requested", lang, "fallback_lang", fbLang, "voice", v.ID)
						return v.ID
					}
				}
			}
		}
	}

	// Return first registered voice even if not installed (will error at synth time)
	if ok && len(voices) > 0 {
		return voices[0].ID
	}
	return ""
}

// isModelInstalled checks if a model's .onnx file exists locally.
func (b *PiperBackend) isModelInstalled(voiceID string) bool {
	return b.resolveModelPath(voiceID) != ""
}

// resolveModelPath finds the full path to a Piper voice model .onnx file.
func (b *PiperBackend) resolveModelPath(voiceModel string) string {
	onnxName := voiceModel
	if !strings.HasSuffix(onnxName, ".onnx") {
		onnxName = voiceModel + ".onnx"
	}

	searchDirs := []string{}
	if b.modelDir != "" {
		searchDirs = append(searchDirs,
			filepath.Join(b.modelDir, "voices", "custom", voiceModel),
			filepath.Join(b.modelDir, "voices", "custom"),
			filepath.Join(b.modelDir, "voices"),
			filepath.Join(b.modelDir, "custom"),
			b.modelDir,
		)
	}
	if b.projectRoot != "" {
		searchDirs = append(searchDirs,
			filepath.Join(b.projectRoot, "models", "voices"),
			filepath.Join(b.projectRoot, "models"),
		)
	}

	for _, dir := range searchDirs {
		fullPath := filepath.Join(dir, onnxName)
		if _, err := os.Stat(fullPath); err == nil {
			abs, _ := filepath.Abs(fullPath)
			return abs
		}
	}
	return ""
}

// getModelSampleRate reads sample rate from the model's .onnx.json config.
func (b *PiperBackend) getModelSampleRate(voiceModel string) int {
	modelPath := b.resolveModelPath(voiceModel)
	if modelPath == "" {
		return 0
	}
	jsonPath := modelPath + ".json"
	data, err := os.ReadFile(jsonPath)
	if err != nil {
		return 0
	}

	var cfg struct {
		Audio struct {
			SampleRate int `json:"sample_rate"`
		} `json:"audio"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return 0
	}
	return cfg.Audio.SampleRate
}

// findPiperBinary locates the Piper binary.
func (b *PiperBackend) findPiperBinary() {
	piperExe := "piper"
	if runtime.GOOS == "windows" {
		piperExe = "piper.exe"
	}

	searchPaths := []string{}

	if b.projectRoot != "" {
		searchPaths = append(searchPaths,
			filepath.Join(b.projectRoot, "tools", "piper", piperExe),
			filepath.Join(b.projectRoot, "piper", piperExe),
		)
	}

	if exePath, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exePath)
		searchPaths = append(searchPaths,
			filepath.Join(exeDir, "tools", "piper", piperExe),
			filepath.Join(exeDir, "..", "tools", "piper", piperExe),
		)
	}

	if wd, err := os.Getwd(); err == nil {
		searchPaths = append(searchPaths,
			filepath.Join(wd, "tools", "piper", piperExe),
		)
	}

	if path, err := exec.LookPath(piperExe); err == nil {
		searchPaths = append(searchPaths, path)
	}

	for _, sp := range searchPaths {
		abs, err := filepath.Abs(sp)
		if err != nil {
			continue
		}
		if _, err := os.Stat(abs); err == nil {
			b.piperPath = abs
			b.logger.Info("found piper binary", "path", abs)
			return
		}
	}

	b.logger.Warn("piper binary not found — piper backend unavailable")
}
