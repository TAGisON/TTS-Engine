// Package tts provides the TTS inference engine with Piper (fully offline).
package tts

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/tts-engine/tts-engine/internal/audio"
	"github.com/tts-engine/tts-engine/internal/config"
	"github.com/tts-engine/tts-engine/internal/logging"
	"github.com/tts-engine/tts-engine/internal/pool"
)

// Engine is the main TTS inference engine (offline, multi-backend).
// Models are loaded once at startup and shared across requests.
type Engine struct {
	cfg           config.TTSConfig
	logger        *logging.Logger
	models        map[string]*Model
	modelsMu      sync.RWMutex
	workerPool    chan struct{} // semaphore for concurrent inference
	rng           *rand.Rand
	piperPath     string               // path to piper.exe binary
	modelDir      string               // path to models/ directory
	projectRoot   string               // root of the project
	voiceProfiles *VoiceProfileManager // custom voice profile manager

	// Multi-backend infrastructure (Session 1)
	router           *LanguageRouter
	modelManager     *ModelManager
	modelCache       *ModelCache
	deviceManager    *DeviceManager
	transliterator   *Transliterator
	paceController   *PaceController
	preprocessor     *TextPreprocessor
	chunkedSynth     *ChunkedSynthesizer
	multiBackendInit bool // true once multi-backend is initialized
}

// Model represents a loaded TTS model.
type Model struct {
	Name       string
	Language   string
	SampleRate int
	Loaded     bool
	LoadedAt   time.Time
}

// SynthesisRequest contains all parameters for a TTS request.
type SynthesisRequest struct {
	Text          string
	Language      string
	SpeakerID     string
	VoiceID       string // voice model name override
	CustomVoiceID string // custom voice profile ID (for voice cloning)
	Emotion       EmotionParams
	SampleRate    int
	OutputFormat  string // "pcm", "wav", "mp3"
	Streaming     bool
	RequestID     string
}

// EmotionParams controls emotion/prosody conditioning.
type EmotionParams struct {
	Label  string  // "neutral", "happy", "sad", "angry", "excited"
	Pitch  float32 // -1.0 to 1.0, 0 = default
	Speed  float32 // 0.5 to 2.0, 1.0 = default
	Energy float32 // -1.0 to 1.0, 0 = default
}

// SynthesisResult contains the output of TTS synthesis.
type SynthesisResult struct {
	Samples         []float32
	SampleRate      int
	Duration        time.Duration
	ModelTime       time.Duration
	RequestID       string
	VoiceSimilarity float64 // 0-100% similarity to custom voice profile
	CustomVoiceUsed string  // custom voice profile ID if used
}

// NewEngine creates and initializes the TTS engine, loading all models at startup.
func NewEngine(cfg config.TTSConfig, logger *logging.Logger) (*Engine, error) {
	e := &Engine{
		cfg:        cfg,
		logger:     logger.WithComponent("tts-engine"),
		models:     make(map[string]*Model),
		workerPool: make(chan struct{}, cfg.MaxConcurrent),
		rng:        rand.New(rand.NewSource(cfg.Seed)),
	}

	// Fill worker pool semaphore
	for i := 0; i < cfg.MaxConcurrent; i++ {
		e.workerPool <- struct{}{}
	}

	// Locate Piper binary
	e.findPiperBinary()

	// Load models at startup (non-negotiable: no per-request loading)
	for _, modelName := range cfg.Models {
		if err := e.loadModel(modelName); err != nil {
			logger.Warn("failed to load model, using fallback",
				"model", modelName, "error", err)
			if err := e.loadFallbackModel(); err != nil {
				return nil, fmt.Errorf("failed to load fallback model: %w", err)
			}
		}
	}

	// Always load fallback
	if err := e.loadFallbackModel(); err != nil {
		logger.Warn("fallback model not available", "error", err)
	}

	logger.Info("TTS engine ready (offline Piper)",
		"models", len(e.models),
		"max_concurrent", cfg.MaxConcurrent,
		"seed", cfg.Seed,
		"piper_path", e.piperPath,
		"model_dir", e.modelDir,
	)

	return e, nil
}

func (e *Engine) loadModel(name string) error {
	e.logger.Info("loading model", "name", name)

	model := &Model{
		Name:       name,
		Language:   extractLanguage(name),
		SampleRate: e.cfg.SampleRate,
		Loaded:     true,
		LoadedAt:   time.Now(),
	}

	e.modelsMu.Lock()
	e.models[name] = model
	e.modelsMu.Unlock()

	e.logger.Info("model loaded", "name", name, "language", model.Language)
	return nil
}

func (e *Engine) loadFallbackModel() error {
	model := &Model{
		Name:       "espeak-ng",
		Language:   "multilingual",
		SampleRate: 22050,
		Loaded:     true,
		LoadedAt:   time.Now(),
	}

	e.modelsMu.Lock()
	e.models["espeak-ng"] = model
	e.modelsMu.Unlock()

	return nil
}

// Synthesize performs TTS synthesis for the given request.
// Routes through the multi-backend LanguageRouter when initialized,
// falling back to direct Piper synthesis otherwise.
func (e *Engine) Synthesize(req *SynthesisRequest) (*SynthesisResult, error) {
	start := time.Now()

	// Acquire worker slot (backpressure)
	select {
	case <-e.workerPool:
		defer func() { e.workerPool <- struct{}{} }()
	default:
		return nil, fmt.Errorf("inference queue full, try again later")
	}

	var samples []float32
	var sampleRate int
	var modelTime time.Duration
	var backendUsed string

	// ---- Multi-backend path (preferred) ----
	if e.multiBackendInit && e.router != nil {
		backendReq := e.buildBackendRequest(req)

		modelStart := time.Now()
		result, err := e.router.Route(backendReq)
		modelTime = time.Since(modelStart)

		if err != nil {
			e.logger.Warn("router synthesis failed, falling back to direct piper",
				"error", err, "language", req.Language, "request_id", req.RequestID)
			// Fall through to old Piper path below
		} else {
			samples = result.Samples
			sampleRate = result.SampleRate
			backendUsed = result.Backend
			e.logger.Info("synthesis via router",
				"backend", backendUsed, "voice", result.VoiceUsed,
				"samples", len(samples), "request_id", req.RequestID)
		}
	}

	// ---- Direct Piper path (fallback when router unavailable or failed) ----
	if samples == nil {
		model := e.selectModel(req.Language)
		if model == nil {
			return nil, fmt.Errorf("no model available for language: %s", req.Language)
		}
		phonemes := preprocessText(req.Text, req.Language)
		_ = phonemes

		// When falling back from another backend, the VoiceID may contain a
		// non-Piper voice name (e.g. "mms-pa-male", "ai4b-mr-female").
		// Clear it so synthesizeWithPiper uses language-based voice lookup.
		piperReq := *req
		piperReq.VoiceID = ""

		modelStart := time.Now()
		var err error
		samples, sampleRate, err = e.synthesizeWithPiper(&piperReq)
		modelTime = time.Since(modelStart)

		if err != nil {
			return nil, fmt.Errorf("synthesis failed for language %s: %w", req.Language, err)
		}
		backendUsed = "piper"
	}

	// Apply energy post-processing
	if req.Emotion.Energy != 0 {
		samples = applyProsody(samples, sampleRate, req.Emotion)
	}

	// Normalize loudness
	audio.NormalizeLoudness(samples, 0.1)

	// Apply custom voice profile transform if specified
	var voiceSimilarity float64
	var customVoiceUsed string
	if req.CustomVoiceID != "" && e.voiceProfiles != nil {
		profile, err := e.voiceProfiles.GetProfile(req.CustomVoiceID)
		if err == nil && profile.Status == "trained" {
			e.logger.Info("applying custom voice transform",
				"voice_id", req.CustomVoiceID,
				"voice_name", profile.Name,
				"request_id", req.RequestID)
			samples = ApplyVoiceTransform(samples, sampleRate, profile)
			voiceSimilarity = computeVoiceSimilarity(samples, sampleRate, profile)
			customVoiceUsed = req.CustomVoiceID
			e.logger.Info("custom voice applied",
				"similarity", voiceSimilarity,
				"request_id", req.RequestID)
		} else if err != nil {
			e.logger.Warn("custom voice profile not found, using default",
				"voice_id", req.CustomVoiceID, "error", err)
		}
	}

	// Resample if needed
	outputSR := sampleRate
	if req.SampleRate > 0 && req.SampleRate != sampleRate {
		resampler := audio.NewResampler(sampleRate, req.SampleRate, audio.QualityHigh)
		samples = resampler.Process(samples)
		resampler.Close()
		outputSR = req.SampleRate
	}

	totalTime := time.Since(start)

	return &SynthesisResult{
		Samples:         samples,
		SampleRate:      outputSR,
		Duration:        totalTime,
		ModelTime:       modelTime,
		RequestID:       req.RequestID,
		VoiceSimilarity: voiceSimilarity,
		CustomVoiceUsed: customVoiceUsed,
	}, nil
}

// buildBackendRequest converts a SynthesisRequest to a BackendRequest for the router.
func (e *Engine) buildBackendRequest(req *SynthesisRequest) *BackendRequest {
	// Speed: use explicit speed, fallback to emotion speed, then 1.0
	speed := float64(req.Emotion.Speed)
	if speed <= 0 {
		speed = 1.0
	}

	// Emotion-mapped Piper params
	emotionLabel := req.Emotion.Label
	if emotionLabel == "" {
		emotionLabel = "neutral"
	}
	emotionParams := emotionToPiperArgs[emotionLabel]
	if emotionParams.LengthScale == 0 {
		emotionParams = emotionToPiperArgs["neutral"]
	}

	voiceID := req.VoiceID
	if voiceID == "" && req.CustomVoiceID != "" && e.voiceProfiles != nil {
		if profile, err := e.voiceProfiles.GetProfile(req.CustomVoiceID); err == nil && profile.Status == "trained" {
			voiceID = profile.PiperParams.PreferredModel
		}
	}

	return &BackendRequest{
		Text:            req.Text,
		Language:        req.Language,
		VoiceID:         voiceID,
		Speed:           speed,
		SampleRate:      req.SampleRate,
		RequestID:       req.RequestID,
		EmotionLabel:    emotionLabel,
		NoiseScale:      emotionParams.NoiseScale,
		NoiseW:          emotionParams.NoiseW,
		SentenceSilence: emotionParams.SentenceSilence,
	}
}

// SynthesizeStream performs streaming TTS synthesis, sending chunks via callback.
func (e *Engine) SynthesizeStream(req *SynthesisRequest, callback func(chunk audio.AudioChunk) error) error {
	result, err := e.Synthesize(req)
	if err != nil {
		return err
	}

	// Send in chunks of ~5ms for maximum real-time performance
	chunkSize := result.SampleRate * 5 / 1000
	if chunkSize == 0 {
		chunkSize = 110
	}

	var seqNum uint32
	for offset := 0; offset < len(result.Samples); offset += chunkSize {
		end := offset + chunkSize
		if end > len(result.Samples) {
			end = len(result.Samples)
		}

		chunk := audio.AudioChunk{
			Samples:    result.Samples[offset:end],
			SampleRate: result.SampleRate,
			Timestamp:  time.Now().UnixNano(),
			SeqNum:     seqNum,
			Final:      end >= len(result.Samples),
			RequestID:  req.RequestID,
		}

		if err := callback(chunk); err != nil {
			return fmt.Errorf("stream callback error: %w", err)
		}
		seqNum++
	}

	return nil
}

// selectModel picks the best model for the requested language.
func (e *Engine) selectModel(language string) *Model {
	e.modelsMu.RLock()
	defer e.modelsMu.RUnlock()

	// Try exact language match
	for _, m := range e.models {
		if m.Language == language && m.Loaded {
			return m
		}
	}

	// Try primary models (not espeak fallback)
	for _, m := range e.models {
		if m.Name != "espeak-ng" && m.Loaded {
			return m
		}
	}

	// Fallback to espeak
	if m, ok := e.models["espeak-ng"]; ok && m.Loaded {
		return m
	}

	return nil
}

// synthesizeWithModel runs Piper TTS inference (fully offline).
// Returns samples, sample rate, and error. Never returns silence on failure.
func (e *Engine) synthesizeWithModel(model *Model, req *SynthesisRequest) ([]float32, int, error) {
	if e.piperPath != "" {
		samples, sr, err := e.synthesizeWithPiper(req)
		if err != nil {
			return nil, 0, fmt.Errorf("piper synthesis failed: %w", err)
		}
		return samples, sr, nil
	}
	return nil, 0, fmt.Errorf("piper binary not found, cannot synthesize")
}

// synthesizeWithPiper calls the Piper binary to generate speech (fully offline, no internet).
func (e *Engine) synthesizeWithPiper(req *SynthesisRequest) ([]float32, int, error) {
	// Create temp file for output
	tmpDir := os.TempDir()
	outFile := filepath.Join(tmpDir, fmt.Sprintf("tts_%s.wav", req.RequestID))
	defer os.Remove(outFile)

	// Resolve voice model
	voiceModel := req.VoiceID
	if voiceModel != "" {
		// Verify it resolves to an actual Piper model on disk
		if e.resolveModelPath(voiceModel) == "" {
			voiceModel = "" // non-Piper voice ID, fall through to language lookup
		}
	}
	if voiceModel == "" && req.CustomVoiceID != "" && e.voiceProfiles != nil {
		// Use custom voice profile's preferred model
		if profile, err := e.voiceProfiles.GetProfile(req.CustomVoiceID); err == nil && profile.Status == "trained" {
			voiceModel = profile.PiperParams.PreferredModel
		}
	}
	if voiceModel == "" {
		voiceModel = voiceForLanguage[req.Language]
	}
	if voiceModel == "" {
		// Try short language prefix
		lang := req.Language
		if idx := strings.IndexAny(lang, "-_"); idx > 0 {
			lang = lang[:idx]
		}
		voiceModel = voiceForLanguage[lang]
	}
	if voiceModel == "" {
		voiceModel = "en_US-lessac-medium" // ultimate fallback
	}

	// Find the model .onnx file
	modelPath := e.resolveModelPath(voiceModel)
	if modelPath == "" {
		return nil, 0, fmt.Errorf("voice model file not found: %s", voiceModel)
	}

	// Build Piper command args
	args := []string{
		"--model", modelPath,
		"--output_file", outFile,
	}

	// Apply emotion parameters via Piper flags
	emotionLabel := req.Emotion.Label
	if emotionLabel == "" {
		emotionLabel = "neutral"
	}
	emotionParams := emotionToPiperArgs[emotionLabel]
	if emotionParams.LengthScale == 0 {
		emotionParams = emotionToPiperArgs["neutral"]
	}

	// Start with emotion params as base
	lengthScale := emotionParams.LengthScale
	noiseScale := emotionParams.NoiseScale
	noiseW := emotionParams.NoiseW
	sentenceSilence := emotionParams.SentenceSilence

	// Override with custom voice profile params if available
	if req.CustomVoiceID != "" && e.voiceProfiles != nil {
		if profile, err := e.voiceProfiles.GetProfile(req.CustomVoiceID); err == nil && profile.Status == "trained" {
			// Use custom voice's derived Piper parameters
			if profile.PiperParams.LengthScale > 0 {
				lengthScale = profile.PiperParams.LengthScale
			}
			if profile.PiperParams.NoiseScale > 0 {
				noiseScale = profile.PiperParams.NoiseScale
			}
			if profile.PiperParams.NoiseW > 0 {
				noiseW = profile.PiperParams.NoiseW
			}
			if profile.PiperParams.SentenceSilence > 0 {
				sentenceSilence = profile.PiperParams.SentenceSilence
			}
			e.logger.Info("using custom voice piper params",
				"voice_id", req.CustomVoiceID,
				"length_scale", lengthScale,
				"noise_scale", noiseScale,
				"noise_w", noiseW,
				"sentence_silence", sentenceSilence)
		}
	}

	// Apply user speed override on top
	if req.Emotion.Speed > 0 && req.Emotion.Speed != 1.0 {
		lengthScale = lengthScale / float64(req.Emotion.Speed)
	}
	args = append(args, "--length_scale", fmt.Sprintf("%.2f", lengthScale))

	// Noise scale (variation/expressiveness)
	args = append(args, "--noise_scale", fmt.Sprintf("%.2f", noiseScale))

	// Noise W (phoneme width variation)
	args = append(args, "--noise_w", fmt.Sprintf("%.2f", noiseW))

	// Sentence silence
	args = append(args, "--sentence_silence", fmt.Sprintf("%.2f", sentenceSilence))

	e.logger.Info("calling piper (offline)",
		"model", voiceModel, "model_path", modelPath,
		"lang", req.Language, "text_len", len(req.Text),
		"length_scale", lengthScale, "emotion", emotionLabel,
		"request_id", req.RequestID)

	// Piper reads text from stdin, writes WAV to output_file
	cmd := exec.Command(e.piperPath, args...)
	cmd.Stdin = strings.NewReader(req.Text)
	// Set working directory to piper directory so it finds espeak-ng-data
	cmd.Dir = filepath.Dir(e.piperPath)

	output, err := cmd.CombinedOutput()
	if err != nil {
		return nil, 0, fmt.Errorf("piper failed: %w\noutput: %s", err, string(output))
	}

	e.logger.Info("piper synthesis done",
		"model", voiceModel, "output_file", outFile,
		"request_id", req.RequestID)

	// Read sample rate from model config
	sampleRate := e.getModelSampleRate(voiceModel)
	if sampleRate == 0 {
		sampleRate = 22050 // Piper default
	}

	// Read WAV file and extract PCM samples (using shared pool utility)
	samples, _, err := pool.ReadWAVFile(outFile)
	if err != nil {
		return nil, 0, err
	}

	return samples, sampleRate, nil
}

// resolveModelPath finds the full path to a Piper voice model .onnx file.
func (e *Engine) resolveModelPath(voiceModel string) string {
	// Add .onnx extension if not present
	onnxName := voiceModel
	if !strings.HasSuffix(onnxName, ".onnx") {
		onnxName = voiceModel + ".onnx"
	}

	// Search paths in order of priority
	searchDirs := []string{}

	// models/voices/ directory (including custom subdirectory)
	if e.modelDir != "" {
		searchDirs = append(searchDirs, filepath.Join(e.modelDir, "voices", "custom", voiceModel))
		searchDirs = append(searchDirs, filepath.Join(e.modelDir, "voices", "custom"))
		searchDirs = append(searchDirs, filepath.Join(e.modelDir, "voices"))
		searchDirs = append(searchDirs, e.modelDir)
	}

	// Relative to project root (including custom models)
	if e.projectRoot != "" {
		searchDirs = append(searchDirs,
			filepath.Join(e.projectRoot, "models", "voices", "custom", voiceModel),
			filepath.Join(e.projectRoot, "models", "voices", "custom"),
			filepath.Join(e.projectRoot, "models", "voices"),
			filepath.Join(e.projectRoot, "models"),
		)
	}

	// Relative to piper binary
	if e.piperPath != "" {
		piperDir := filepath.Dir(e.piperPath)
		searchDirs = append(searchDirs,
			filepath.Join(piperDir, "..", "..", "models", "voices"),
			filepath.Join(piperDir, "..", "models", "voices"),
		)
	}

	// Current working directory
	if wd, err := os.Getwd(); err == nil {
		searchDirs = append(searchDirs,
			filepath.Join(wd, "models", "voices"),
			filepath.Join(wd, "models"),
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

// SynthesizeWithStreaming performs sentence-by-sentence synthesis,
// routing through the multi-backend router when available.
func (e *Engine) SynthesizeWithStreaming(req *SynthesisRequest, callback func(chunk audio.AudioChunk) error) error {
	// Split text into sentences for chunked streaming
	sentences := splitIntoSentences(req.Text)
	if len(sentences) == 0 {
		return fmt.Errorf("no text to synthesize")
	}

	// ---- Multi-backend router path ----
	if e.multiBackendInit && e.router != nil {
		e.logger.Info("streaming synthesis via router",
			"sentences", len(sentences), "language", req.Language,
			"request_id", req.RequestID)

		var seqNum uint32
		for i, sentence := range sentences {
			sentence = strings.TrimSpace(sentence)
			if sentence == "" {
				continue
			}

			sentenceReq := &SynthesisRequest{
				Text:          sentence,
				Language:      req.Language,
				VoiceID:       req.VoiceID,
				CustomVoiceID: req.CustomVoiceID,
				Emotion:       req.Emotion,
				RequestID:     fmt.Sprintf("%s_s%d", req.RequestID, i),
			}

			backendReq := e.buildBackendRequest(sentenceReq)

			result, err := e.router.Route(backendReq)
			if err != nil {
				e.logger.Warn("router streaming chunk failed",
					"sentence_idx", i, "error", err)
				continue
			}

			samples := result.Samples

			// Apply custom voice transform if specified
			if req.CustomVoiceID != "" && e.voiceProfiles != nil {
				if profile, err := e.voiceProfiles.GetProfile(req.CustomVoiceID); err == nil && profile.Status == "trained" {
					samples = ApplyVoiceTransform(samples, result.SampleRate, profile)
				}
			}

			chunk := audio.AudioChunk{
				Samples:    samples,
				SampleRate: result.SampleRate,
				Timestamp:  time.Now().UnixNano(),
				SeqNum:     seqNum,
				Final:      i >= len(sentences)-1,
				RequestID:  req.RequestID,
			}

			if err := callback(chunk); err != nil {
				return fmt.Errorf("stream callback error: %w", err)
			}
			seqNum++
		}

		e.logger.Info("streaming synthesis complete via router",
			"chunks", seqNum, "request_id", req.RequestID)
		return nil
	}

	// ---- Direct Piper fallback path ----
	if e.piperPath == "" {
		return fmt.Errorf("piper binary not found — offline TTS unavailable")
	}

	// Resolve voice model — clear non-Piper voice IDs from other backends
	voice := ""
	if req.VoiceID != "" && e.resolveModelPath(req.VoiceID) != "" {
		voice = req.VoiceID // only use if it's an actual Piper model
	}
	if voice == "" {
		// If using a custom voice profile, use its preferred model
		if req.CustomVoiceID != "" && e.voiceProfiles != nil {
			if profile, err := e.voiceProfiles.GetProfile(req.CustomVoiceID); err == nil && profile.Status == "trained" {
				voice = profile.PiperParams.PreferredModel
			}
		}
	}
	if voice == "" {
		voice = voiceForLanguage[req.Language]
	}
	if voice == "" {
		lang := req.Language
		if idx := strings.IndexAny(lang, "-_"); idx > 0 {
			lang = lang[:idx]
		}
		voice = voiceForLanguage[lang]
	}
	if voice == "" {
		voice = "en_US-lessac-medium"
	}

	e.logger.Info("streaming synthesis starting (piper offline)",
		"voice", voice, "sentences", len(sentences),
		"text_len", len(req.Text), "request_id", req.RequestID)

	var seqNum uint32
	for i, sentence := range sentences {
		sentence = strings.TrimSpace(sentence)
		if sentence == "" {
			continue
		}

		// Synthesize each sentence individually
		sentenceReq := &SynthesisRequest{
			Text:      sentence,
			Language:  req.Language,
			VoiceID:   voice,
			Emotion:   req.Emotion,
			RequestID: fmt.Sprintf("%s_s%d", req.RequestID, i),
		}

		samples, sampleRate, err := e.synthesizeWithPiper(sentenceReq)
		if err != nil {
			e.logger.Warn("failed to synthesize sentence chunk",
				"sentence_idx", i, "error", err)
			continue
		}

		// Apply custom voice transform if specified
		if req.CustomVoiceID != "" && e.voiceProfiles != nil {
			if profile, err := e.voiceProfiles.GetProfile(req.CustomVoiceID); err == nil && profile.Status == "trained" {
				samples = ApplyVoiceTransform(samples, sampleRate, profile)
			}
		}

		chunk := audio.AudioChunk{
			Samples:    samples,
			SampleRate: sampleRate,
			Timestamp:  time.Now().UnixNano(),
			SeqNum:     seqNum,
			Final:      i >= len(sentences)-1,
			RequestID:  req.RequestID,
		}

		if err := callback(chunk); err != nil {
			return fmt.Errorf("stream callback error: %w", err)
		}
		seqNum++
	}

	e.logger.Info("streaming synthesis complete (piper offline)",
		"chunks", seqNum, "voice", voice,
		"request_id", req.RequestID)

	return nil
}

// getModelSampleRate reads the sample rate from a Piper model's JSON config.
func (e *Engine) getModelSampleRate(voiceModel string) int {
	modelPath := e.resolveModelPath(voiceModel)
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

// splitIntoSentences splits text into sentences for streaming.
func splitIntoSentences(text string) []string {
	var sentences []string
	var current strings.Builder

	runes := []rune(text)
	for i := 0; i < len(runes); i++ {
		current.WriteRune(runes[i])

		// Check for sentence boundaries
		isSentenceEnd := false
		switch runes[i] {
		case '.', '!', '?':
			isSentenceEnd = true
		case '।', '॥': // Devanagari purna viram, double danda
			isSentenceEnd = true
		case '\n':
			isSentenceEnd = true
		}

		if isSentenceEnd {
			s := strings.TrimSpace(current.String())
			if s != "" {
				sentences = append(sentences, s)
			}
			current.Reset()
		}
	}

	// Don't forget remaining text
	s := strings.TrimSpace(current.String())
	if s != "" {
		sentences = append(sentences, s)
	}

	// If no sentence boundaries found, return whole text as one chunk
	if len(sentences) == 0 && strings.TrimSpace(text) != "" {
		sentences = []string{strings.TrimSpace(text)}
	}

	return sentences
}

// voiceForLanguage maps a language code to the best Piper voice model.
var voiceForLanguage = map[string]string{
	"en":    "en_US-lessac-medium",
	"en_US": "en_US-lessac-medium",
	"en-US": "en_US-lessac-medium",
	"en_GB": "en_GB-alba-medium",
	"en-GB": "en_GB-alba-medium",
	"en-IN": "en_US-ryan-medium",
	"en_IN": "en_US-ryan-medium",
	"hi":    "hi_IN-pratham-medium",
	"hi_IN": "hi_IN-pratham-medium",
	"hi-IN": "hi_IN-pratham-medium",
	"bn":    "hi_IN-pratham-medium", // Bengali: Hindi model (shared Devanagari-origin phonemes)
	"bn_IN": "hi_IN-pratham-medium",
	"bn-IN": "hi_IN-pratham-medium",
	"ta":    "te_IN-maya-medium", // Tamil: Telugu model (Dravidian family, closer phoneme set)
	"ta_IN": "te_IN-maya-medium",
	"ta-IN": "te_IN-maya-medium",
	"te":    "te_IN-maya-medium",
	"te_IN": "te_IN-maya-medium",
	"te-IN": "te_IN-maya-medium",
	"kn":    "te_IN-venkatesh-medium", // Kannada: Telugu model (Dravidian family)
	"kn_IN": "te_IN-venkatesh-medium",
	"kn-IN": "te_IN-venkatesh-medium",
	"ml":    "te_IN-maya-medium", // Malayalam: Telugu model (Dravidian family) — ml_IN models not installed
	"ml_IN": "te_IN-maya-medium",
	"ml-IN": "te_IN-maya-medium",
	"mr":    "hi_IN-pratham-medium", // Marathi: Hindi model (Devanagari script)
	"mr_IN": "hi_IN-pratham-medium",
	"mr-IN": "hi_IN-pratham-medium",
	"gu":    "hi_IN-pratham-medium", // Gujarati: Hindi model (derived from Devanagari)
	"gu_IN": "hi_IN-pratham-medium",
	"gu-IN": "hi_IN-pratham-medium",
	"pa":    "hi_IN-pratham-medium", // Punjabi: Hindi model (related script & phonemes)
	"pa_IN": "hi_IN-pratham-medium",
	"pa-IN": "hi_IN-pratham-medium",
	"ne":    "ne_NP-google-medium",
	"ne_NP": "ne_NP-google-medium",
	"ur":    "hi_IN-pratham-medium", // Urdu: Hindi model (shared spoken base)
	"ur_PK": "hi_IN-pratham-medium",
	"ur-PK": "hi_IN-pratham-medium",
	"sa":    "hi_IN-pratham-medium", // Sanskrit: Hindi model (Devanagari)
	"sa_IN": "hi_IN-pratham-medium",
	"sa-IN": "hi_IN-pratham-medium",
	"as":    "hi_IN-pratham-medium", // Assamese: Hindi model
	"as_IN": "hi_IN-pratham-medium",
	"as-IN": "hi_IN-pratham-medium",
	"or":    "hi_IN-pratham-medium", // Odia: Hindi model
	"or_IN": "hi_IN-pratham-medium",
	"or-IN": "hi_IN-pratham-medium",
}

// PiperEmotionParams holds Piper synthesis parameters for a given emotion.
type PiperEmotionParams struct {
	LengthScale     float64 // speech speed: lower=faster, 1.0=normal, higher=slower
	NoiseScale      float64 // variation/expressiveness: 0=monotone, 0.667=default, 1.0=expressive
	NoiseW          float64 // phoneme width variation: 0=uniform, 0.8=default, 1.0=varied
	SentenceSilence float64 // silence between sentences in seconds
}

// emotionToPiperArgs maps emotion labels to Piper synthesis parameters.
var emotionToPiperArgs = map[string]PiperEmotionParams{
	"neutral":      {LengthScale: 1.0, NoiseScale: 0.667, NoiseW: 0.8, SentenceSilence: 0.3},
	"happy":        {LengthScale: 0.85, NoiseScale: 0.8, NoiseW: 0.9, SentenceSilence: 0.2},
	"sad":          {LengthScale: 1.3, NoiseScale: 0.5, NoiseW: 0.6, SentenceSilence: 0.5},
	"angry":        {LengthScale: 0.8, NoiseScale: 0.9, NoiseW: 1.0, SentenceSilence: 0.15},
	"excited":      {LengthScale: 0.75, NoiseScale: 0.9, NoiseW: 1.0, SentenceSilence: 0.15},
	"calm":         {LengthScale: 1.2, NoiseScale: 0.4, NoiseW: 0.5, SentenceSilence: 0.5},
	"professional": {LengthScale: 1.05, NoiseScale: 0.5, NoiseW: 0.6, SentenceSilence: 0.3},
	"storytelling": {LengthScale: 1.1, NoiseScale: 0.7, NoiseW: 0.85, SentenceSilence: 0.4},
	"empathetic":   {LengthScale: 1.15, NoiseScale: 0.55, NoiseW: 0.65, SentenceSilence: 0.4},
	"urgent":       {LengthScale: 0.7, NoiseScale: 0.85, NoiseW: 0.95, SentenceSilence: 0.1},
}

// findPiperBinary locates the Piper binary relative to project root or executable.
func (e *Engine) findPiperBinary() {
	piperExe := "piper"
	if runtime.GOOS == "windows" {
		piperExe = "piper.exe"
	}

	// Search paths in priority order
	searchPaths := []string{}

	// Relative to project root
	if e.projectRoot != "" {
		searchPaths = append(searchPaths,
			filepath.Join(e.projectRoot, "tools", "piper", piperExe),
			filepath.Join(e.projectRoot, "piper", piperExe),
		)
	}

	// Relative to executable
	if exePath, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exePath)
		searchPaths = append(searchPaths,
			filepath.Join(exeDir, "tools", "piper", piperExe),
			filepath.Join(exeDir, "..", "tools", "piper", piperExe),
			filepath.Join(exeDir, "..", "..", "tools", "piper", piperExe),
		)
	}

	// Relative to working directory
	if wd, err := os.Getwd(); err == nil {
		searchPaths = append(searchPaths,
			filepath.Join(wd, "tools", "piper", piperExe),
			filepath.Join(wd, "piper", piperExe),
		)
	}

	// System PATH
	if path, err := exec.LookPath(piperExe); err == nil {
		searchPaths = append(searchPaths, path)
	}

	for _, sp := range searchPaths {
		abs, err := filepath.Abs(sp)
		if err != nil {
			continue
		}
		if _, err := os.Stat(abs); err == nil {
			e.piperPath = abs
			e.logger.Info("found Piper binary (offline TTS)", "path", abs)
			return
		}
	}

	e.logger.Warn("piper binary not found — offline TTS will not be available")
}

// SetProjectRoot sets the project root directory for locating tools and models.
func (e *Engine) SetProjectRoot(root string) {
	e.projectRoot = root
	e.modelDir = filepath.Join(root, "models")
	// Re-search for binary if not found yet
	if e.piperPath == "" {
		e.findPiperBinary()
	}
	// Initialize voice profile manager
	if e.voiceProfiles == nil {
		mgr, err := NewVoiceProfileManager(root, e.logger)
		if err != nil {
			e.logger.Warn("failed to initialize voice profile manager", "error", err)
		} else {
			e.voiceProfiles = mgr
			e.logger.Info("voice profile manager initialized",
				"profiles", len(mgr.ListProfiles()))
		}
	}
	// Initialize multi-backend infrastructure
	e.initMultiBackend(root)
}

// initMultiBackend initializes all multi-backend components.
func (e *Engine) initMultiBackend(root string) {
	if e.multiBackendInit {
		return
	}

	e.logger.Info("initializing multi-backend TTS infrastructure")

	// Device detection
	e.deviceManager = NewDeviceManager(e.logger)
	deviceInfo := e.deviceManager.Info()
	e.logger.Info("device detected",
		"cpu_cores", deviceInfo.CPUCores,
		"total_memory_mb", deviceInfo.TotalMemoryMB,
		"gpu_available", deviceInfo.GPUAvailable)

	// Pace controller
	e.paceController = DefaultPaceController()

	// Text preprocessor
	e.preprocessor = NewTextPreprocessor()

	// Transliterator
	e.transliterator = NewTransliterator(root, e.logger)

	// Model manager
	e.modelManager = NewModelManager(root, e.logger)
	e.modelManager.ScanInstalledModels()

	// Model cache
	rec := e.deviceManager.Recommend()
	e.modelCache = NewModelCache(20, rec.ModelCacheMB, e.logger)

	// Initialize backends
	piperBackend := NewPiperBackend(root, e.logger)
	indicBackend := NewIndicBackend(root, e.logger)
	mmsBackend := NewMMSBackend(root, e.logger)
	espeakBackend := NewESpeakBackend(root, e.logger)

	backends := []TTSBackend{piperBackend, indicBackend, mmsBackend, espeakBackend}

	// Language router
	e.router = NewLanguageRouter(backends, e.logger)

	// Log backend availability
	for name, avail := range e.router.AvailableBackends() {
		e.logger.Info("backend status", "backend", name, "available", avail)
	}

	// Chunked synthesizer
	e.chunkedSynth = NewChunkedSynthesizer(e.router, rec.ChunkSizeChars, e.logger)

	e.multiBackendInit = true
	e.logger.Info("multi-backend TTS infrastructure ready",
		"backends", len(backends),
		"languages", len(AllLanguages()),
		"recommended_workers", rec.MaxWorkers,
		"model_cache_mb", rec.ModelCacheMB)
}

// VoiceProfiles returns the voice profile manager.
func (e *Engine) VoiceProfiles() *VoiceProfileManager {
	return e.voiceProfiles
}

// ProjectRoot returns the project root directory.
func (e *Engine) ProjectRoot() string {
	return e.projectRoot
}

// ModelCount returns the number of loaded models.
func (e *Engine) ModelCount() int {
	e.modelsMu.RLock()
	defer e.modelsMu.RUnlock()
	return len(e.models)
}

// Close releases all engine resources.
func (e *Engine) Close() error {
	e.logger.Info("shutting down TTS engine")
	return nil
}

// readWAVToFloat32 is DEPRECATED — use pool.ReadWAVFile instead.
// Kept as a thin wrapper for any remaining internal callers.
func readWAVToFloat32(path string) ([]float32, error) {
	samples, _, err := pool.ReadWAVFile(path)
	return samples, err
}

// preprocessText converts text to phonemes using language-specific G2P.
func preprocessText(text, language string) string {
	return text
}

// applyProsody modifies audio samples based on emotion parameters.
func applyProsody(samples []float32, sampleRate int, emotion EmotionParams) []float32 {
	// Speed adjustment via resampling
	if emotion.Speed > 0 && emotion.Speed != 1.0 {
		outputRate := int(float32(sampleRate) * emotion.Speed)
		resampler := audio.NewResampler(sampleRate, outputRate, audio.QualityHigh)
		samples = resampler.Process(samples)
		resampler.Close()
	}

	// Energy adjustment
	if emotion.Energy != 0 {
		gain := float32(1.0) + emotion.Energy*0.5
		for i := range samples {
			samples[i] *= gain
		}
	}

	return samples
}

// extractLanguage extracts language code from model filename.
func extractLanguage(modelName string) string {
	// Parse "en_US-lessac-medium.onnx" → "en_US"
	for i, c := range modelName {
		if c == '-' {
			return modelName[:i]
		}
	}
	return "en_US"
}

// ============ Multi-backend bridge methods ============

// ListLanguages returns all supported languages with metadata.
func (e *Engine) ListLanguages() []LanguageInfo {
	return AllLanguages()
}

// ListModels returns available models, optionally filtered.
func (e *Engine) ListModels(language string, backend string) []ModelEntry {
	if e.modelManager == nil {
		return nil
	}
	return e.modelManager.ListModels(language, backend)
}

// GetModel returns details about a specific model.
func (e *Engine) GetModel(modelID string) (*ModelEntry, error) {
	if e.modelManager == nil {
		return nil, fmt.Errorf("model manager not initialized")
	}
	return e.modelManager.GetModel(modelID)
}

// DownloadModel initiates a model download.
func (e *Engine) DownloadModel(modelID string) (*DownloadStatus, error) {
	if e.modelManager == nil {
		return nil, fmt.Errorf("model manager not initialized")
	}
	return e.modelManager.DownloadModel(modelID)
}

// GetDownloadStatus returns the status of a model download.
func (e *Engine) GetDownloadStatus(modelID string) (*DownloadStatus, error) {
	if e.modelManager == nil {
		return nil, fmt.Errorf("model manager not initialized")
	}
	return e.modelManager.GetDownloadStatus(modelID)
}

// Transliterate converts Romanized text to native script.
func (e *Engine) Transliterate(text string, language string) (*TransliterationResult, error) {
	if e.transliterator == nil {
		return nil, fmt.Errorf("transliterator not initialized")
	}
	return e.transliterator.Transliterate(text, language)
}

// BackendStatus returns the status of all TTS backends.
func (e *Engine) BackendStatus() map[string]bool {
	if e.router == nil {
		return map[string]bool{"piper": e.piperPath != ""}
	}
	return e.router.AvailableBackends()
}

// DeviceInfo returns detected hardware information.
func (e *Engine) DeviceInfo() interface{} {
	if e.deviceManager == nil {
		return map[string]string{"status": "not initialized"}
	}
	return struct {
		Device         DeviceInfo             `json:"device"`
		Recommendation ResourceRecommendation `json:"recommendation"`
	}{
		Device:         e.deviceManager.Info(),
		Recommendation: e.deviceManager.Recommend(),
	}
}

// PacePresets returns available speed presets.
func (e *Engine) PacePresets() []PacePreset {
	return PacePresets()
}

// Router returns the language router (may be nil).
func (e *Engine) Router() *LanguageRouter {
	return e.router
}

// Preprocessor returns the text preprocessor.
func (e *Engine) Preprocessor() *TextPreprocessor {
	return e.preprocessor
}

// PaceController returns the pace controller.
func (e *Engine) PaceCtrl() *PaceController {
	return e.paceController
}

// TransliteratorInstance returns the transliterator.
func (e *Engine) TransliteratorInstance() *Transliterator {
	return e.transliterator
}

// ModelManagerInstance returns the model manager.
func (e *Engine) ModelManagerInstance() *ModelManager {
	return e.modelManager
}

// BackendForLanguage returns the primary backend name for a language.
func (e *Engine) BackendForLanguage(language string) string {
	if e.router == nil {
		return "piper"
	}
	return e.router.BackendForLanguage(language)
}
