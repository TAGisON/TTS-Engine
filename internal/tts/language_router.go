// Package tts — language_router.go routes synthesis requests to the best available backend.
// Priority: Native quality backend → fallback chain → eSpeak.
//
// Backend selection order per language group:
//   Piper Languages  (en_US, en_GB, en_IN, hi_IN, te_IN, ml_IN, ne_NP): Piper > eSpeak
//   AI4Bharat Langs  (mr_IN, bn_IN, gu_IN, ta_IN, kn_IN, as_IN, or_IN): AI4Bharat > MMS > Piper > eSpeak
//   MMS Languages    (pa_IN, ur_PK):                                     MMS > Piper > eSpeak
//   Sanskrit         (sa_IN):                                            Piper > eSpeak (no MMS model)
package tts

import (
	"fmt"
	"strings"
	"sync"

	"github.com/tts-engine/tts-engine/internal/logging"
)

// LanguageRouter manages backend selection and routing.
type LanguageRouter struct {
	backends       []TTSBackend
	backendsByName map[string]TTSBackend
	routingTable   map[string][]string // language → ordered list of backend names
	mu             sync.RWMutex
	logger         *logging.Logger
}

// NewLanguageRouter creates a router with the given backends.
func NewLanguageRouter(backends []TTSBackend, logger *logging.Logger) *LanguageRouter {
	lr := &LanguageRouter{
		backends:       backends,
		backendsByName: make(map[string]TTSBackend),
		routingTable:   make(map[string][]string),
		logger:         logger.WithComponent("language-router"),
	}

	for _, b := range backends {
		lr.backendsByName[b.Name()] = b
	}

	lr.buildRoutingTable()
	return lr
}

// buildRoutingTable creates the priority-ordered routing for each language.
func (lr *LanguageRouter) buildRoutingTable() {
	lr.mu.Lock()
	defer lr.mu.Unlock()

	// Piper-first languages
	piperLangs := []string{"en_US", "en_GB", "en_IN", "hi_IN", "te_IN", "ml_IN", "ne_NP"}
	for _, lang := range piperLangs {
		lr.routingTable[lang] = []string{"piper", "espeak"}
	}

	// AI4Bharat-first languages (fallback to MMS, then Piper with Hindi if needed, then eSpeak)
	indicLangs := []string{"mr_IN", "bn_IN", "gu_IN", "ta_IN", "kn_IN", "as_IN", "or_IN"}
	for _, lang := range indicLangs {
		lr.routingTable[lang] = []string{"ai4bharat", "mms", "piper", "espeak"}
	}

	// MMS-first languages
	mmsLangs := []string{"pa_IN", "ur_PK"}
	for _, lang := range mmsLangs {
		lr.routingTable[lang] = []string{"mms", "piper", "espeak"}
	}

	// Sanskrit — no MMS model available; try Piper then eSpeak
	lr.routingTable["sa_IN"] = []string{"piper", "espeak"}
}

// Route selects the best backend for a synthesis request and executes it.
func (lr *LanguageRouter) Route(req *BackendRequest) (*BackendResult, error) {
	lang := NormalizeLanguageCode(req.Language)
	req.Language = lang

	lr.mu.RLock()
	chain, ok := lr.routingTable[lang]
	lr.mu.RUnlock()

	if !ok {
		// Unknown language — try all backends in order
		chain = []string{"piper", "ai4bharat", "mms", "espeak"}
		lr.logger.Warn("unknown language, trying all backends", "language", lang, "request_id", req.RequestID)
	}

	var lastErr error
	for _, backendName := range chain {
		b, exists := lr.backendsByName[backendName]
		if !exists {
			continue
		}

		if !b.IsAvailable() {
			lr.logger.Debug("backend unavailable, trying next",
				"backend", backendName, "language", lang, "request_id", req.RequestID)
			continue
		}

		lr.logger.Info("routing to backend",
			"backend", backendName, "language", lang, "request_id", req.RequestID)

		result, err := b.Synthesize(req)
		if err != nil {
			lastErr = err
			lr.logger.Warn("backend synthesis failed, trying next",
				"backend", backendName, "language", lang,
				"error", err.Error(), "request_id", req.RequestID)
			continue
		}

		return result, nil
	}

	if lastErr != nil {
		return nil, fmt.Errorf("all backends failed for language %s: %w", lang, lastErr)
	}
	return nil, fmt.Errorf("no backend available for language: %s", lang)
}

// RouteWithBackend routes to a specific backend by name.
func (lr *LanguageRouter) RouteWithBackend(req *BackendRequest, backendName string) (*BackendResult, error) {
	b, exists := lr.backendsByName[backendName]
	if !exists {
		return nil, fmt.Errorf("backend not found: %s", backendName)
	}
	if !b.IsAvailable() {
		return nil, fmt.Errorf("backend %s is not available", backendName)
	}
	return b.Synthesize(req)
}

// ListAllVoices returns all voices from all backends.
func (lr *LanguageRouter) ListAllVoices() []VoiceInfo {
	var allVoices []VoiceInfo
	for _, b := range lr.backends {
		if b.IsAvailable() || b.Name() == "piper" { // Always show piper voices even if models missing
			allVoices = append(allVoices, b.ListVoices("")...)
		}
	}
	return allVoices
}

// ListVoicesForLanguage returns voices available for a specific language.
func (lr *LanguageRouter) ListVoicesForLanguage(language string) []VoiceInfo {
	lang := NormalizeLanguageCode(language)
	var voices []VoiceInfo
	for _, b := range lr.backends {
		voices = append(voices, b.ListVoices(lang)...)
	}
	return voices
}

// AvailableBackends returns names and status of all backends.
func (lr *LanguageRouter) AvailableBackends() map[string]bool {
	status := make(map[string]bool)
	for _, b := range lr.backends {
		status[b.Name()] = b.IsAvailable()
	}
	return status
}

// GetBackend returns a specific backend by name.
func (lr *LanguageRouter) GetBackend(name string) (TTSBackend, bool) {
	b, ok := lr.backendsByName[name]
	return b, ok
}

// BackendForLanguage returns the name of the primary backend for a language.
func (lr *LanguageRouter) BackendForLanguage(language string) string {
	lang := NormalizeLanguageCode(language)
	lr.mu.RLock()
	chain, ok := lr.routingTable[lang]
	lr.mu.RUnlock()

	if ok && len(chain) > 0 {
		return chain[0]
	}
	return "unknown"
}

// NormalizeLanguageCode normalizes various language code formats to our canonical form.
// Examples: "hi" → "hi_IN", "hindi" → "hi_IN", "hi-IN" → "hi_IN", "marathi" → "mr_IN".
func NormalizeLanguageCode(code string) string {
	code = strings.TrimSpace(code)
	if code == "" {
		return "en_US"
	}

	// Already in canonical form
	if _, ok := espeakLanguageMap[code]; ok {
		return code
	}

	// Replace hyphens with underscores
	normalized := strings.Replace(code, "-", "_", -1)
	if _, ok := espeakLanguageMap[normalized]; ok {
		return normalized
	}

	lower := strings.ToLower(code)

	// Short code mapping
	shortMap := map[string]string{
		"en":      "en_US",
		"hi":      "hi_IN",
		"te":      "te_IN",
		"ml":      "ml_IN",
		"ne":      "ne_NP",
		"mr":      "mr_IN",
		"bn":      "bn_IN",
		"gu":      "gu_IN",
		"ta":      "ta_IN",
		"kn":      "kn_IN",
		"pa":      "pa_IN",
		"ur":      "ur_PK",
		"sa":      "sa_IN",
		"as":      "as_IN",
		"or":      "or_IN",
	}

	if mapped, ok := shortMap[lower]; ok {
		return mapped
	}

	// Full language name mapping
	nameMap := map[string]string{
		"english":    "en_US",
		"hindi":      "hi_IN",
		"telugu":     "te_IN",
		"malayalam":  "ml_IN",
		"nepali":     "ne_NP",
		"marathi":    "mr_IN",
		"bengali":    "bn_IN",
		"gujarati":   "gu_IN",
		"tamil":      "ta_IN",
		"kannada":    "kn_IN",
		"punjabi":    "pa_IN",
		"urdu":       "ur_PK",
		"sanskrit":   "sa_IN",
		"assamese":   "as_IN",
		"odia":       "or_IN",
		"oriya":      "or_IN",
		"bangla":     "bn_IN",
	}

	if mapped, ok := nameMap[lower]; ok {
		return mapped
	}

	// Return as-is if no mapping found
	return code
}
