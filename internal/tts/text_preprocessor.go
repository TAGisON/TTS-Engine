// Package tts — text_preprocessor.go handles text normalization, script detection,
// and input preparation before synthesis.
//
// Key functions:
// - Detect if text is in Romanized form vs native script
// - Normalize punctuation, numbers, abbreviations
// - Split text into sentences for chunk-based processing
// - Handle mixed-script input (e.g., Hindi with English words)
package tts

import (
	"regexp"
	"strings"
	"unicode"
)

// ScriptType represents the writing system of text.
type ScriptType string

const (
	ScriptLatin      ScriptType = "latin"
	ScriptDevanagari ScriptType = "devanagari"
	ScriptBengali    ScriptType = "bengali"
	ScriptGujarati   ScriptType = "gujarati"
	ScriptGurmukhi   ScriptType = "gurmukhi"
	ScriptTamil      ScriptType = "tamil"
	ScriptTelugu     ScriptType = "telugu"
	ScriptKannada    ScriptType = "kannada"
	ScriptMalayalam  ScriptType = "malayalam"
	ScriptArabic     ScriptType = "arabic"
	ScriptOdia       ScriptType = "odia"
	ScriptUnknown    ScriptType = "unknown"
)

// TextPreprocessor provides text normalization and analysis.
type TextPreprocessor struct{}

// NewTextPreprocessor creates a new text preprocessor.
func NewTextPreprocessor() *TextPreprocessor {
	return &TextPreprocessor{}
}

// DetectScript identifies the primary writing system used in the text.
func (tp *TextPreprocessor) DetectScript(text string) ScriptType {
	counts := map[ScriptType]int{}

	for _, r := range text {
		if unicode.IsSpace(r) || unicode.IsPunct(r) || unicode.IsDigit(r) {
			continue
		}
		switch {
		case r >= 0x0900 && r <= 0x097F:
			counts[ScriptDevanagari]++
		case r >= 0x0980 && r <= 0x09FF:
			counts[ScriptBengali]++
		case r >= 0x0A00 && r <= 0x0A7F:
			counts[ScriptGurmukhi]++
		case r >= 0x0A80 && r <= 0x0AFF:
			counts[ScriptGujarati]++
		case r >= 0x0B00 && r <= 0x0B7F:
			counts[ScriptOdia]++
		case r >= 0x0B80 && r <= 0x0BFF:
			counts[ScriptTamil]++
		case r >= 0x0C00 && r <= 0x0C7F:
			counts[ScriptTelugu]++
		case r >= 0x0C80 && r <= 0x0CFF:
			counts[ScriptKannada]++
		case r >= 0x0D00 && r <= 0x0D7F:
			counts[ScriptMalayalam]++
		case r >= 0x0600 && r <= 0x06FF:
			counts[ScriptArabic]++
		case (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z'):
			counts[ScriptLatin]++
		}
	}

	maxType := ScriptUnknown
	maxCount := 0
	for st, c := range counts {
		if c > maxCount {
			maxType = st
			maxCount = c
		}
	}
	return maxType
}

// IsRomanized detects if text appears to be Romanized Indian language text.
// This is heuristic: text in Latin script for a language that shouldn't be Latin.
func (tp *TextPreprocessor) IsRomanized(text string, language string) bool {
	script := tp.DetectScript(text)

	// If the text is in Latin script and the language expects a different script, it's Romanized
	if script != ScriptLatin {
		return false
	}

	expectedScripts := map[string]ScriptType{
		"hi_IN": ScriptDevanagari,
		"mr_IN": ScriptDevanagari,
		"ne_NP": ScriptDevanagari,
		"sa_IN": ScriptDevanagari,
		"bn_IN": ScriptBengali,
		"as_IN": ScriptBengali,
		"gu_IN": ScriptGujarati,
		"pa_IN": ScriptGurmukhi,
		"ta_IN": ScriptTamil,
		"te_IN": ScriptTelugu,
		"kn_IN": ScriptKannada,
		"ml_IN": ScriptMalayalam,
		"or_IN": ScriptOdia,
		"ur_PK": ScriptArabic,
	}

	lang := NormalizeLanguageCode(language)
	expected, exists := expectedScripts[lang]
	if !exists {
		return false // English or unknown language
	}

	return script != expected
}

// ExpectedScript returns the expected script for a language.
func (tp *TextPreprocessor) ExpectedScript(language string) ScriptType {
	scripts := map[string]ScriptType{
		"en_US": ScriptLatin,
		"en_GB": ScriptLatin,
		"en_IN": ScriptLatin,
		"hi_IN": ScriptDevanagari,
		"mr_IN": ScriptDevanagari,
		"ne_NP": ScriptDevanagari,
		"sa_IN": ScriptDevanagari,
		"bn_IN": ScriptBengali,
		"as_IN": ScriptBengali,
		"gu_IN": ScriptGujarati,
		"pa_IN": ScriptGurmukhi,
		"ta_IN": ScriptTamil,
		"te_IN": ScriptTelugu,
		"kn_IN": ScriptKannada,
		"ml_IN": ScriptMalayalam,
		"or_IN": ScriptOdia,
		"ur_PK": ScriptArabic,
	}

	lang := NormalizeLanguageCode(language)
	if s, ok := scripts[lang]; ok {
		return s
	}
	return ScriptLatin
}

// NormalizeText cleans and normalizes text for synthesis.
func (tp *TextPreprocessor) NormalizeText(text string) string {
	// Trim whitespace
	text = strings.TrimSpace(text)
	if text == "" {
		return text
	}

	// Normalize various Unicode spaces to regular space
	text = strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) {
			return ' '
		}
		return r
	}, text)

	// Collapse multiple spaces
	spaceRegex := regexp.MustCompile(`\s{2,}`)
	text = spaceRegex.ReplaceAllString(text, " ")

	// Normalize quotes to simple quotes
	text = strings.NewReplacer(
		"\u201C", "\"", "\u201D", "\"", // left/right double quotes
		"\u2018", "'", "\u2019", "'", // left/right single quotes
		"\u2013", "-", "\u2014", "-", // en/em dashes
		"\u2026", "...", // ellipsis
	).Replace(text)

	return text
}

// SplitSentences splits text into sentences for chunk-based processing.
// Respects Indian language sentence endings (purna viram ।) and standard punctuation.
func (tp *TextPreprocessor) SplitSentences(text string) []string {
	if text == "" {
		return nil
	}

	// Split on sentence-ending punctuation including:
	// . ? ! (standard), । (Devanagari purna viram), ॥ (double danda)
	re := regexp.MustCompile(`[.!?।॥]+\s*`)
	parts := re.Split(text, -1)

	var sentences []string
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p != "" {
			sentences = append(sentences, p)
		}
	}

	// If no sentence splits found, return the whole text as one sentence
	if len(sentences) == 0 && text != "" {
		sentences = []string{text}
	}

	return sentences
}

// SplitChunks splits text into chunks suitable for synthesis.
// Each chunk is at most maxChars long, splitting at sentence boundaries.
func (tp *TextPreprocessor) SplitChunks(text string, maxChars int) []string {
	if maxChars <= 0 {
		maxChars = 500
	}

	sentences := tp.SplitSentences(text)
	if len(sentences) <= 1 && len(text) <= maxChars {
		return sentences
	}

	var chunks []string
	var current strings.Builder

	for _, sent := range sentences {
		if current.Len() > 0 && current.Len()+len(sent)+2 > maxChars {
			chunks = append(chunks, strings.TrimSpace(current.String()))
			current.Reset()
		}

		// Handle individual sentences longer than maxChars
		if len(sent) > maxChars {
			if current.Len() > 0 {
				chunks = append(chunks, strings.TrimSpace(current.String()))
				current.Reset()
			}
			// Split long sentence by commas, semicolons
			subParts := splitByDelims(sent, maxChars)
			chunks = append(chunks, subParts...)
			continue
		}

		if current.Len() > 0 {
			current.WriteString(". ")
		}
		current.WriteString(sent)
	}

	if current.Len() > 0 {
		chunks = append(chunks, strings.TrimSpace(current.String()))
	}

	return chunks
}

// splitByDelims splits a long sentence by secondary delimiters (commas, semicolons).
func splitByDelims(text string, maxChars int) []string {
	re := regexp.MustCompile(`[,;:]+\s*`)
	parts := re.Split(text, -1)

	var chunks []string
	var current strings.Builder

	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}

		if current.Len() > 0 && current.Len()+len(p)+2 > maxChars {
			chunks = append(chunks, strings.TrimSpace(current.String()))
			current.Reset()
		}

		// Single part longer than max — force split by words
		if len(p) > maxChars {
			if current.Len() > 0 {
				chunks = append(chunks, strings.TrimSpace(current.String()))
				current.Reset()
			}
			chunks = append(chunks, splitByWords(p, maxChars)...)
			continue
		}

		if current.Len() > 0 {
			current.WriteString(", ")
		}
		current.WriteString(p)
	}

	if current.Len() > 0 {
		chunks = append(chunks, strings.TrimSpace(current.String()))
	}

	return chunks
}

// splitByWords splits text by word boundaries to fit within maxChars.
func splitByWords(text string, maxChars int) []string {
	words := strings.Fields(text)
	var chunks []string
	var current strings.Builder

	for _, w := range words {
		if current.Len() > 0 && current.Len()+len(w)+1 > maxChars {
			chunks = append(chunks, strings.TrimSpace(current.String()))
			current.Reset()
		}
		if current.Len() > 0 {
			current.WriteByte(' ')
		}
		current.WriteString(w)
	}

	if current.Len() > 0 {
		chunks = append(chunks, strings.TrimSpace(current.String()))
	}
	return chunks
}

// DetectMixedScript checks if text contains a mix of Latin and Indic scripts.
func (tp *TextPreprocessor) DetectMixedScript(text string) bool {
	hasLatin := false
	hasIndic := false

	for _, r := range text {
		if unicode.IsSpace(r) || unicode.IsPunct(r) || unicode.IsDigit(r) {
			continue
		}
		if (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') {
			hasLatin = true
		}
		if r >= 0x0900 && r <= 0x0D7F { // covers all Indian scripts
			hasIndic = true
		}
		if hasLatin && hasIndic {
			return true
		}
	}
	return false
}
