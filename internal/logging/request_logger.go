// Package logging — request_logger.go provides enhanced structured logging for TTS requests.
// Captures full request lifecycle: preprocessing, transliteration, backend selection,
// synthesis, postprocessing, and delivery timing.
package logging

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// RequestLog captures the complete lifecycle of a TTS request.
type RequestLog struct {
	RequestID       string            `json:"request_id"`
	Timestamp       time.Time         `json:"timestamp"`
	ClientIP        string            `json:"client_ip,omitempty"`
	UserAgent       string            `json:"user_agent,omitempty"`

	// Input
	InputText       string            `json:"input_text,omitempty"`
	InputLength     int               `json:"input_length"`
	Language        string            `json:"language"`
	VoiceID         string            `json:"voice_id,omitempty"`
	Speed           float64           `json:"speed"`
	Emotion         string            `json:"emotion,omitempty"`
	OutputFormat    string            `json:"output_format,omitempty"`

	// Processing
	Transliterated    bool              `json:"transliterated"`
	TranslitMethod    string            `json:"translit_method,omitempty"`
	TranslitDurationMS int64            `json:"translit_duration_ms,omitempty"`
	DetectedScript    string            `json:"detected_script,omitempty"`
	ChunksTotal       int               `json:"chunks_total,omitempty"`
	ChunksCompleted   int               `json:"chunks_completed,omitempty"`

	// Backend
	BackendUsed     string            `json:"backend_used"`
	BackendFallback bool              `json:"backend_fallback"`
	BackendChain    []string          `json:"backend_chain,omitempty"`
	VoiceUsed       string            `json:"voice_used,omitempty"`

	// Output
	SampleRate      int               `json:"sample_rate,omitempty"`
	SamplesCount    int               `json:"samples_count,omitempty"`
	AudioDurationMS int64             `json:"audio_duration_ms,omitempty"`
	OutputBytes     int64             `json:"output_bytes,omitempty"`

	// Timing
	TotalDurationMS     int64          `json:"total_duration_ms"`
	QueueDurationMS     int64          `json:"queue_duration_ms,omitempty"`
	PreprocessDurationMS int64         `json:"preprocess_duration_ms,omitempty"`
	SynthesisDurationMS int64          `json:"synthesis_duration_ms,omitempty"`
	PostprocessDurationMS int64        `json:"postprocess_duration_ms,omitempty"`
	StreamingDurationMS int64          `json:"streaming_duration_ms,omitempty"`

	// Status
	Success       bool              `json:"success"`
	ErrorMessage  string            `json:"error_message,omitempty"`
	ErrorCode     string            `json:"error_code,omitempty"`
	HTTPStatus    int               `json:"http_status,omitempty"`

	// Custom fields
	Extra         map[string]interface{} `json:"extra,omitempty"`
}

// RequestTimer tracks timing for different phases of request processing.
type RequestTimer struct {
	start        time.Time
	phases       map[string]time.Duration
	currentPhase string
	phaseStart   time.Time
}

// NewRequestTimer creates a new request timer.
func NewRequestTimer() *RequestTimer {
	return &RequestTimer{
		start:  time.Now(),
		phases: make(map[string]time.Duration),
	}
}

// StartPhase begins timing a named phase.
func (rt *RequestTimer) StartPhase(name string) {
	if rt.currentPhase != "" {
		rt.EndPhase()
	}
	rt.currentPhase = name
	rt.phaseStart = time.Now()
}

// EndPhase ends the current phase timing.
func (rt *RequestTimer) EndPhase() {
	if rt.currentPhase != "" {
		rt.phases[rt.currentPhase] = time.Since(rt.phaseStart)
		rt.currentPhase = ""
	}
}

// Total returns the total elapsed time since the timer was created.
func (rt *RequestTimer) Total() time.Duration {
	return time.Since(rt.start)
}

// Phase returns the duration of a specific phase.
func (rt *RequestTimer) Phase(name string) time.Duration {
	return rt.phases[name]
}

// Summary returns a string summary of all phase timings.
func (rt *RequestTimer) Summary() string {
	rt.EndPhase() // End any current phase

	parts := make([]string, 0, len(rt.phases)+1)
	for name, dur := range rt.phases {
		parts = append(parts, fmt.Sprintf("%s=%dms", name, dur.Milliseconds()))
	}
	parts = append(parts, fmt.Sprintf("total=%dms", rt.Total().Milliseconds()))
	return strings.Join(parts, " ")
}

// ApplyToLog writes phase timings into a RequestLog.
func (rt *RequestTimer) ApplyToLog(log *RequestLog) {
	rt.EndPhase()

	log.TotalDurationMS = rt.Total().Milliseconds()

	if d, ok := rt.phases["queue"]; ok {
		log.QueueDurationMS = d.Milliseconds()
	}
	if d, ok := rt.phases["preprocess"]; ok {
		log.PreprocessDurationMS = d.Milliseconds()
	}
	if d, ok := rt.phases["synthesis"]; ok {
		log.SynthesisDurationMS = d.Milliseconds()
	}
	if d, ok := rt.phases["postprocess"]; ok {
		log.PostprocessDurationMS = d.Milliseconds()
	}
	if d, ok := rt.phases["streaming"]; ok {
		log.StreamingDurationMS = d.Milliseconds()
	}
}

// RequestLogger writes structured request logs.
type RequestLogger struct {
	logger *Logger
}

// NewRequestLogger creates a new request logger.
func NewRequestLogger(logger *Logger) *RequestLogger {
	return &RequestLogger{
		logger: logger.WithComponent("request"),
	}
}

// Log writes a completed request log.
func (rl *RequestLogger) Log(reqLog *RequestLog) {
	if reqLog.Timestamp.IsZero() {
		reqLog.Timestamp = time.Now()
	}

	// Determine log level based on outcome
	if reqLog.Success {
		rl.logger.Info("tts_request_complete",
			"request_id", reqLog.RequestID,
			"language", reqLog.Language,
			"backend", reqLog.BackendUsed,
			"voice", reqLog.VoiceUsed,
			"input_len", reqLog.InputLength,
			"total_ms", reqLog.TotalDurationMS,
			"synthesis_ms", reqLog.SynthesisDurationMS,
			"samples", reqLog.SamplesCount,
			"transliterated", reqLog.Transliterated,
			"speed", reqLog.Speed,
		)
	} else {
		rl.logger.Error("tts_request_failed",
			"request_id", reqLog.RequestID,
			"language", reqLog.Language,
			"backend", reqLog.BackendUsed,
			"error", reqLog.ErrorMessage,
			"error_code", reqLog.ErrorCode,
			"total_ms", reqLog.TotalDurationMS,
			"input_len", reqLog.InputLength,
		)
	}
}

// LogJSON writes the full request log as a JSON line for audit/analytics.
func (rl *RequestLogger) LogJSON(reqLog *RequestLog) {
	data, err := json.Marshal(reqLog)
	if err != nil {
		rl.logger.Error("failed to marshal request log", "error", err)
		return
	}
	rl.logger.Info(string(data))
}
