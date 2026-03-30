// Package tts — transliterator.go converts Romanized Indian text to native scripts.
// Uses a two-tier approach:
//  1. IndicXlit (ML-based, high quality) — via Python subprocess
//  2. Aksharamukha (rule-based, deterministic) — via Python subprocess
//  3. Built-in basic rules — for common patterns when Python unavailable
package tts

import (
	"encoding/json"
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/tts-engine/tts-engine/internal/logging"
)

// Transliterator handles Romanized → native script conversion.
type Transliterator struct {
	pythonPath   string
	scriptPath   string
	projectRoot  string
	preprocessor *TextPreprocessor
	logger       *logging.Logger
}

// TransliterationResult holds the result of transliteration.
type TransliterationResult struct {
	OriginalText       string  `json:"original_text"`
	TransliteratedText string  `json:"transliterated_text"`
	SourceScript       string  `json:"source_script"`
	TargetScript       string  `json:"target_script"`
	Method             string  `json:"method"` // "indicxlit", "aksharamukha", "builtin"
	Language           string  `json:"language"`
	Confidence         float64 `json:"confidence"`
	DurationMS         int64   `json:"duration_ms"`
}

// NewTransliterator creates a new Transliterator instance.
func NewTransliterator(projectRoot string, logger *logging.Logger) *Transliterator {
	t := &Transliterator{
		projectRoot:  projectRoot,
		scriptPath:   filepath.Join(projectRoot, "scripts", "transliterate.py"),
		preprocessor: NewTextPreprocessor(),
		logger:       logger.WithComponent("transliterator"),
	}
	t.findPython()
	return t
}

// Transliterate converts Romanized text to native script for the given language.
func (t *Transliterator) Transliterate(text string, language string) (*TransliterationResult, error) {
	start := time.Now()
	lang := NormalizeLanguageCode(language)

	result := &TransliterationResult{
		OriginalText: text,
		Language:     lang,
		SourceScript: "latin",
		TargetScript: string(t.preprocessor.ExpectedScript(lang)),
	}

	// Check if transliteration is needed
	if !t.preprocessor.IsRomanized(text, lang) {
		result.TransliteratedText = text
		result.Method = "none"
		result.Confidence = 1.0
		result.DurationMS = time.Since(start).Milliseconds()
		return result, nil
	}

	// Try Python-based transliteration first (IndicXlit → Aksharamukha)
	if t.pythonPath != "" {
		pyResult, err := t.transliteratePython(text, lang)
		if err == nil {
			result.TransliteratedText = pyResult.TransliteratedText
			result.Method = pyResult.Method
			result.Confidence = pyResult.Confidence
			result.DurationMS = time.Since(start).Milliseconds()

			t.logger.Info("transliteration complete",
				"language", lang, "method", result.Method,
				"confidence", result.Confidence,
				"duration_ms", result.DurationMS)
			return result, nil
		}
		t.logger.Warn("python transliteration failed, using builtin", "error", err.Error())
	}

	// Fallback: basic built-in transliteration rules
	transliterated := t.builtinTransliterate(text, lang)
	result.TransliteratedText = transliterated
	result.Method = "builtin"
	result.Confidence = 0.5
	result.DurationMS = time.Since(start).Milliseconds()

	return result, nil
}

// NeedsTransliteration checks if text requires transliteration for the given language.
func (t *Transliterator) NeedsTransliteration(text string, language string) bool {
	return t.preprocessor.IsRomanized(text, language)
}

// transliteratePython calls the Python transliteration script.
func (t *Transliterator) transliteratePython(text string, language string) (*TransliterationResult, error) {
	// Extract short language code
	langShort := language
	if idx := strings.Index(langShort, "_"); idx > 0 {
		langShort = langShort[:idx]
	}

	args := []string{
		t.scriptPath,
		"--language", langShort,
		"--method", "auto", // Try IndicXlit first, fall back to Aksharamukha, then builtin
	}

	cmd := exec.Command(t.pythonPath, args...)
	cmd.Stdin = strings.NewReader(text)
	cmd.Dir = t.projectRoot

	output, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("transliteration script failed: %w\noutput: %s", err, string(output))
	}

	// Python script outputs: {"text": "...", "method": "...", "confidence": 0.95, "original": "...", ...}
	// We need to match its field names
	var pyOutput struct {
		Text       string  `json:"text"`
		Method     string  `json:"method"`
		Confidence float64 `json:"confidence"`
		Original   string  `json:"original"`
		Language   string  `json:"language"`
		Status     string  `json:"status"`
		Error      string  `json:"error"`
	}
	if err := json.Unmarshal(output, &pyOutput); err != nil {
		// If JSON parse fails, treat the entire output as the transliterated text
		trimmed := strings.TrimSpace(string(output))
		if trimmed == "" {
			return nil, fmt.Errorf("empty transliteration output")
		}
		return &TransliterationResult{
			TransliteratedText: trimmed,
			Method:             "python",
			Confidence:         0.7,
		}, nil
	}

	// Check for error status from Python
	if pyOutput.Status == "error" {
		return nil, fmt.Errorf("transliteration script error: %s", pyOutput.Error)
	}

	if pyOutput.Text == "" {
		return nil, fmt.Errorf("transliteration returned empty text")
	}

	return &TransliterationResult{
		TransliteratedText: pyOutput.Text,
		Method:             pyOutput.Method,
		Confidence:         pyOutput.Confidence,
	}, nil
}

// builtinTransliterate provides basic Romanized → Devanagari conversion.
// This is a simplified version for when Python is unavailable.
// Covers common Hindi/Marathi/Sanskrit Romanized patterns.
func (t *Transliterator) builtinTransliterate(text string, language string) string {
	lang := NormalizeLanguageCode(language)

	// Only support Devanagari-script languages with built-in rules for now
	switch lang {
	case "hi_IN", "mr_IN", "ne_NP", "sa_IN":
		return t.romanToDevanagari(text)
	default:
		// For non-Devanagari languages, return the Romanized text as-is
		// (better to synthesize Romanized than produce incorrect script)
		return text
	}
}

// romanToDevanagari converts Romanized text to Devanagari using basic rules.
// This covers the most common patterns for Hindi/Marathi/Sanskrit.
var romanToDevanagariMap = map[string]string{
	// Vowels
	"aa": "आ", "ee": "ई", "oo": "ऊ", "ai": "ऐ", "au": "औ",
	"a": "अ", "i": "इ", "u": "उ", "e": "ए", "o": "ओ",

	// Consonant clusters (must come before single consonants)
	"kh": "ख", "gh": "घ", "ch": "छ", "jh": "झ",
	"th": "थ", "dh": "ध", "ph": "फ", "bh": "भ",
	"sh": "श", "ng": "ङ",

	// Single consonants
	"k": "क", "g": "ग", "c": "च", "j": "ज",
	"t": "त", "d": "द", "n": "न", "p": "प",
	"b": "ब", "m": "म", "y": "य", "r": "र",
	"l": "ल", "v": "व", "w": "व", "s": "स",
	"h": "ह",
}

func (t *Transliterator) romanToDevanagari(text string) string {
	var result strings.Builder
	text = strings.ToLower(text)
	i := 0

	for i < len(text) {
		matched := false

		// Try 2-char matches first
		if i+2 <= len(text) {
			if dev, ok := romanToDevanagariMap[text[i:i+2]]; ok {
				result.WriteString(dev)
				i += 2
				matched = true
			}
		}

		// Try 1-char matches
		if !matched && i+1 <= len(text) {
			if dev, ok := romanToDevanagariMap[text[i:i+1]]; ok {
				result.WriteString(dev)
				i++
				matched = true
			}
		}

		// Pass through non-matched characters
		if !matched {
			result.WriteByte(text[i])
			i++
		}
	}

	return result.String()
}

// IsAvailable returns whether the transliterator has Python support.
func (t *Transliterator) IsAvailable() bool {
	return t.pythonPath != ""
}

func (t *Transliterator) findPython() {
	for _, name := range pythonSearchOrder() {
		if path, err := exec.LookPath(name); err == nil {
			if validatePython(path) {
				t.pythonPath = path
				t.logger.Info("found python for transliterator", "path", path)
				return
			}
		}
	}
	t.logger.Warn("python not found — advanced transliteration unavailable, using builtin rules")
}
