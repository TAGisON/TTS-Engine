// Package tts — backend.go defines the TTSBackend interface that all TTS engines implement.
// This is the core abstraction enabling multi-engine TTS: Piper, AI4Bharat, MMS-TTS, eSpeak-ng.
package tts

import "time"

// TTSBackend defines the contract for all TTS backends.
// Every backend (Piper, AI4Bharat, MMS-TTS, eSpeak-ng) implements this interface.
type TTSBackend interface {
	// Name returns the backend identifier (e.g., "piper", "ai4bharat", "mms", "espeak").
	Name() string

	// SupportedLanguages returns the list of language codes this backend handles.
	SupportedLanguages() []string

	// Synthesize generates audio from text.
	// speed is 0.25-4.0 (1.0 = normal).
	// Returns PCM float32 samples, sample rate, and error.
	Synthesize(req *BackendRequest) (*BackendResult, error)

	// ListVoices returns available voices for a language.
	// If language is "", returns all voices.
	ListVoices(language string) []VoiceInfo

	// IsAvailable checks if the backend is properly installed and ready.
	IsAvailable() bool

	// Close releases all resources held by this backend.
	Close() error
}

// BackendRequest contains all parameters for a backend synthesis call.
type BackendRequest struct {
	Text       string  // Text to synthesize (in native script, already transliterated)
	Language   string  // Normalized language code (e.g., "hi_IN")
	VoiceID    string  // Specific voice model ID
	Speed      float64 // 0.25 to 4.0, 1.0 = normal
	SampleRate int     // Desired output sample rate (0 = model default)
	RequestID  string  // For correlation logging

	// Piper-specific emotion params (ignored by other backends)
	EmotionLabel    string
	NoiseScale      float64
	NoiseW          float64
	SentenceSilence float64
}

// BackendResult contains the audio output from a backend.
type BackendResult struct {
	Samples    []float32     // PCM float32 audio samples
	SampleRate int           // Native sample rate of the output
	Duration   time.Duration // Time taken for synthesis
	Backend    string        // Which backend produced this
	VoiceUsed  string        // Which voice model was actually used
}

// VoiceInfo describes a single available voice.
type VoiceInfo struct {
	ID        string `json:"id"`        // e.g., "en_GB-alba-medium"
	Name      string `json:"name"`      // e.g., "Alba"
	Language  string `json:"language"`  // e.g., "en_GB"
	Gender    string `json:"gender"`    // "male", "female", "neutral"
	Backend   string `json:"backend"`   // "piper", "ai4bharat", "mms", "espeak"
	Quality   string `json:"quality"`   // "high", "medium", "low"
	Offline   bool   `json:"offline"`   // always true for our system
	Installed bool   `json:"installed"` // whether model files exist locally
	SizeMB    int    `json:"size_mb"`   // model file size
}

// SynthesisProgress reports progress for chunk-based or long-running synthesis.
type SynthesisProgress struct {
	RequestID       string  `json:"request_id"`
	Status          string  `json:"status"`           // "processing", "completed", "error"
	TotalChunks     int     `json:"total_chunks"`
	CompletedChunks int     `json:"completed_chunks"`
	Progress        float64 `json:"progress"`          // 0.0 - 100.0
	CurrentChunk    string  `json:"current_chunk"`     // Text being synthesized (truncated)
	ElapsedMs       int64   `json:"elapsed_ms"`
	EstimatedETAMs  int64   `json:"estimated_eta_ms"`
	AudioReady      bool    `json:"audio_ready"`       // Partial audio available for streaming
	Backend         string  `json:"backend"`           // Which backend is processing
}

// LanguageInfo describes a supported language.
type LanguageInfo struct {
	Code           string   `json:"code"`            // e.g., "hi_IN"
	Name           string   `json:"name"`            // e.g., "Hindi"
	NativeName     string   `json:"native_name"`     // e.g., "हिन्दी"
	Script         string   `json:"script"`          // e.g., "Devanagari"
	RomanizedInput bool     `json:"romanized_input"` // Accepts Romanized input
	Backends       []string `json:"backends"`        // ["piper"]
	VoiceCount     int      `json:"voice_count"`
	HasMale        bool     `json:"has_male"`
	HasFemale      bool     `json:"has_female"`
}

// AllLanguages returns metadata for all 17 supported languages.
func AllLanguages() []LanguageInfo {
	return []LanguageInfo{
		{Code: "en_US", Name: "English (US)", NativeName: "English (US)", Script: "Latin", RomanizedInput: false, Backends: []string{"piper"}, HasMale: true, HasFemale: true},
		{Code: "en_GB", Name: "English (UK)", NativeName: "English (UK)", Script: "Latin", RomanizedInput: false, Backends: []string{"piper"}, HasMale: true, HasFemale: true},
		{Code: "en_IN", Name: "English (Indian)", NativeName: "English (Indian)", Script: "Latin", RomanizedInput: false, Backends: []string{"piper", "ai4bharat"}, HasMale: true, HasFemale: true},
		{Code: "hi_IN", Name: "Hindi", NativeName: "हिन्दी", Script: "Devanagari", RomanizedInput: true, Backends: []string{"piper"}, HasMale: true, HasFemale: true},
		{Code: "te_IN", Name: "Telugu", NativeName: "తెలుగు", Script: "Telugu", RomanizedInput: true, Backends: []string{"piper"}, HasMale: true, HasFemale: true},
		{Code: "ml_IN", Name: "Malayalam", NativeName: "മലയാളം", Script: "Malayalam", RomanizedInput: true, Backends: []string{"piper"}, HasMale: true, HasFemale: true},
		{Code: "ne_NP", Name: "Nepali", NativeName: "नेपाली", Script: "Devanagari", RomanizedInput: true, Backends: []string{"piper"}, HasMale: true, HasFemale: true},
		{Code: "mr_IN", Name: "Marathi", NativeName: "मराठी", Script: "Devanagari", RomanizedInput: true, Backends: []string{"ai4bharat", "mms", "espeak"}, HasMale: true, HasFemale: true},
		{Code: "bn_IN", Name: "Bengali", NativeName: "বাংলা", Script: "Bengali", RomanizedInput: true, Backends: []string{"ai4bharat", "mms", "espeak"}, HasMale: true, HasFemale: true},
		{Code: "gu_IN", Name: "Gujarati", NativeName: "ગુજરાતી", Script: "Gujarati", RomanizedInput: true, Backends: []string{"ai4bharat", "mms", "espeak"}, HasMale: true, HasFemale: true},
		{Code: "ta_IN", Name: "Tamil", NativeName: "தமிழ்", Script: "Tamil", RomanizedInput: true, Backends: []string{"ai4bharat", "mms", "espeak"}, HasMale: true, HasFemale: true},
		{Code: "kn_IN", Name: "Kannada", NativeName: "ಕನ್ನಡ", Script: "Kannada", RomanizedInput: true, Backends: []string{"ai4bharat", "mms", "espeak"}, HasMale: true, HasFemale: true},
		{Code: "pa_IN", Name: "Punjabi", NativeName: "ਪੰਜਾਬੀ", Script: "Gurmukhi", RomanizedInput: true, Backends: []string{"mms", "espeak"}, HasMale: true, HasFemale: true},
		{Code: "ur_PK", Name: "Urdu", NativeName: "اُردُو", Script: "Nastaliq", RomanizedInput: true, Backends: []string{"mms", "espeak"}, HasMale: true, HasFemale: true},
		{Code: "sa_IN", Name: "Sanskrit", NativeName: "संस्कृतम्", Script: "Devanagari", RomanizedInput: true, Backends: []string{"mms", "espeak"}, HasMale: true, HasFemale: true},
		{Code: "as_IN", Name: "Assamese", NativeName: "অসমীয়া", Script: "Assamese", RomanizedInput: true, Backends: []string{"ai4bharat", "mms", "espeak"}, HasMale: true, HasFemale: true},
		{Code: "or_IN", Name: "Odia", NativeName: "ଓଡ଼ିଆ", Script: "Odia", RomanizedInput: true, Backends: []string{"ai4bharat", "mms", "espeak"}, HasMale: true, HasFemale: true},
	}
}
