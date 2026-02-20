// Package tts — backend_espeak.go implements the eSpeak-ng fallback backend.
// eSpeak-ng is a formant-based synthesizer — robotic quality but near-instant (<5ms)
// and supports virtually every language. Used as ultimate fallback.
package tts

import (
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

// ESpeakBackend implements TTSBackend using eSpeak-ng.
type ESpeakBackend struct {
	espeakPath string
	logger     *logging.Logger
}

// espeakLanguageMap maps our language codes to eSpeak-ng voice names.
var espeakLanguageMap = map[string]string{
	"en_US": "en-us",
	"en_GB": "en-gb",
	"en_IN": "en-in",
	"hi_IN": "hi",
	"te_IN": "te",
	"ml_IN": "ml",
	"ne_NP": "ne",
	"mr_IN": "mr",
	"bn_IN": "bn",
	"gu_IN": "gu",
	"ta_IN": "ta",
	"kn_IN": "kn",
	"pa_IN": "pa",
	"ur_PK": "ur",
	"sa_IN": "hi", // Sanskrit — use Hindi as closest available
	"as_IN": "as",
	"or_IN": "or",
}

// NewESpeakBackend creates a new eSpeak-ng fallback backend.
func NewESpeakBackend(projectRoot string, logger *logging.Logger) *ESpeakBackend {
	b := &ESpeakBackend{
		logger: logger.WithComponent("backend-espeak"),
	}
	b.findESpeak(projectRoot)
	return b
}

func (b *ESpeakBackend) Name() string { return "espeak" }

func (b *ESpeakBackend) SupportedLanguages() []string {
	langs := make([]string, 0, len(espeakLanguageMap))
	for k := range espeakLanguageMap {
		langs = append(langs, k)
	}
	return langs
}

func (b *ESpeakBackend) IsAvailable() bool {
	return b.espeakPath != ""
}

func (b *ESpeakBackend) Close() error {
	b.logger.Info("espeak backend closed")
	return nil
}

func (b *ESpeakBackend) ListVoices(language string) []VoiceInfo {
	var voices []VoiceInfo
	if language == "" {
		for lang := range espeakLanguageMap {
			voices = append(voices, b.voicesForLang(lang)...)
		}
	} else {
		lang := NormalizeLanguageCode(language)
		voices = b.voicesForLang(lang)
	}
	return voices
}

func (b *ESpeakBackend) voicesForLang(lang string) []VoiceInfo {
	espeakVoice, ok := espeakLanguageMap[lang]
	if !ok {
		return nil
	}
	return []VoiceInfo{
		{ID: fmt.Sprintf("%s-espeak-male", lang), Name: fmt.Sprintf("eSpeak %s Male", lang), Language: lang, Gender: "male", Backend: "espeak", Quality: "low", Offline: true, Installed: b.IsAvailable(), SizeMB: 0},
		{ID: fmt.Sprintf("%s-espeak-female", lang), Name: fmt.Sprintf("eSpeak %s Female", lang), Language: lang, Gender: "female", Backend: "espeak", Quality: "low", Offline: true, Installed: b.IsAvailable(), SizeMB: 0},
		// Keep internal reference to eSpeak voice name
		{ID: espeakVoice, Name: "internal", Language: lang, Gender: "neutral", Backend: "espeak"},
	}
}

func (b *ESpeakBackend) Synthesize(req *BackendRequest) (*BackendResult, error) {
	if b.espeakPath == "" {
		return nil, fmt.Errorf("espeak-ng not found")
	}

	start := time.Now()

	lang := NormalizeLanguageCode(req.Language)
	espeakVoice, ok := espeakLanguageMap[lang]
	if !ok {
		espeakVoice = "en-us" // fallback to English
	}

	// Determine gender variant
	isFemale := strings.Contains(req.VoiceID, "female")
	if isFemale {
		espeakVoice = espeakVoice + "+f3" // eSpeak female variant
	}

	// Speed: eSpeak uses words-per-minute, default ~175
	speed := req.Speed
	if speed <= 0 {
		speed = 1.0
	}
	wpm := int(175 * speed)

	// Create temp output file
	outFile := filepath.Join(os.TempDir(), fmt.Sprintf("espeak_%s_%d.wav", req.RequestID, time.Now().UnixNano()))
	defer os.Remove(outFile)

	args := []string{
		"-v", espeakVoice,
		"-s", fmt.Sprintf("%d", wpm),
		"-w", outFile,
		req.Text,
	}

	b.logger.Info("espeak synthesize",
		"voice", espeakVoice, "wpm", wpm,
		"text_len", len(req.Text), "request_id", req.RequestID)

	cmd := exec.Command(b.espeakPath, args...)
	output, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("espeak synthesis failed: %w\noutput: %s", err, string(output))
	}

	samples, _, err := pool.ReadWAVFile(outFile)
	if err != nil {
		return nil, fmt.Errorf("failed to read espeak output: %w", err)
	}

	sampleRate := 22050 // eSpeak-ng default

	duration := time.Since(start)

	gender := "male"
	if isFemale {
		gender = "female"
	}
	voiceUsed := fmt.Sprintf("%s-espeak-%s", lang, gender)

	b.logger.Info("espeak synthesis complete",
		"duration_ms", duration.Milliseconds(),
		"samples", len(samples), "request_id", req.RequestID)

	return &BackendResult{
		Samples:    samples,
		SampleRate: sampleRate,
		Duration:   duration,
		Backend:    "espeak",
		VoiceUsed:  voiceUsed,
	}, nil
}

func (b *ESpeakBackend) findESpeak(projectRoot string) {
	espeakExe := "espeak-ng"
	if runtime.GOOS == "windows" {
		espeakExe = "espeak-ng.exe"
	}

	searchPaths := []string{}

	// Inside piper's espeak-ng-data directory
	if projectRoot != "" {
		searchPaths = append(searchPaths,
			filepath.Join(projectRoot, "tools", "piper", espeakExe),
			filepath.Join(projectRoot, "tools", "espeak-ng", espeakExe),
		)
	}

	// System PATH
	if path, err := exec.LookPath(espeakExe); err == nil {
		searchPaths = append(searchPaths, path)
	}

	// Common install locations
	if runtime.GOOS == "windows" {
		searchPaths = append(searchPaths,
			`C:\Program Files\eSpeak NG\espeak-ng.exe`,
			`C:\Program Files (x86)\eSpeak NG\espeak-ng.exe`,
		)
	}

	for _, sp := range searchPaths {
		if _, err := os.Stat(sp); err == nil {
			abs, _ := filepath.Abs(sp)
			b.espeakPath = abs
			b.logger.Info("found espeak-ng", "path", abs)
			return
		}
	}

	b.logger.Warn("espeak-ng not found — fallback synthesis unavailable")
}
