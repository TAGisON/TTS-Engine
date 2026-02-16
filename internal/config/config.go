// Package config provides configuration loading and validation.
package config

import (
	"encoding/json"
	"fmt"
	"os"
	"time"
)

// Config is the root configuration for TTS-Engine.
type Config struct {
	Server     ServerConfig     `json:"server"`
	TTS        TTSConfig        `json:"tts"`
	Audio      AudioConfig      `json:"audio"`
	RTP        RTPConfig        `json:"rtp"`
	Embeddings EmbeddingsConfig `json:"embeddings"`
	Training   TrainingConfig   `json:"training"`
	Security   SecurityConfig   `json:"security"`
	Logging    LoggingConfig    `json:"logging"`
	Metrics    MetricsConfig    `json:"metrics"`
	Resources  ResourceConfig   `json:"resources"`
}

// TrainingConfig defines voice model training settings.
type TrainingConfig struct {
	Enabled          bool    `json:"enabled"`
	PythonPath       string  `json:"python_path"`        // Path to python binary (auto-detect if empty)
	VenvDir          string  `json:"venv_dir"`           // Virtual environment directory
	DatasetDir       string  `json:"dataset_dir"`        // Training dataset output directory
	CheckpointDir    string  `json:"checkpoint_dir"`     // Model checkpoint directory
	CustomModelDir   string  `json:"custom_model_dir"`   // Output directory for trained ONNX models
	Epochs           int     `json:"epochs"`             // Training epochs (more = better quality, slower)
	BatchSize        int     `json:"batch_size"`         // Training batch size (lower for CPU)
	LearningRate     float64 `json:"learning_rate"`      // Learning rate for fine-tuning
	ValidationSplit  float64 `json:"validation_split"`   // Fraction of data for validation
	MinAudioSec      float64 `json:"min_audio_sec"`      // Minimum reference audio duration
	MaxAudioSec      float64 `json:"max_audio_sec"`      // Maximum reference audio duration
	SegmentLengthSec float64 `json:"segment_length_sec"` // Target utterance segment length
	SampleRate       int     `json:"sample_rate"`        // Training sample rate
	NumWorkers       int     `json:"num_workers"`        // Data loading workers
	QualityTarget    float64 `json:"quality_target"`     // Target similarity % (training stops when reached)
	MaxTrainingHours float64 `json:"max_training_hours"` // Maximum training time in hours
	AutoDownload     bool    `json:"auto_download"`      // Auto-download base model if missing
	BaseModel        string  `json:"base_model"`         // Base Piper model for fine-tuning
	UseGPU           bool    `json:"use_gpu"`            // Use GPU if available (CUDA)
}

// ServerConfig defines server endpoint settings.
type ServerConfig struct {
	GRPCAddr      string        `json:"grpc_addr"`
	WebSocketAddr string        `json:"websocket_addr"`
	HTTPAddr      string        `json:"http_addr"`
	TLSCertFile   string        `json:"tls_cert_file"`
	TLSKeyFile    string        `json:"tls_key_file"`
	ReadTimeout   time.Duration `json:"read_timeout"`
	WriteTimeout  time.Duration `json:"write_timeout"`
}

// TTSConfig defines TTS engine settings.
type TTSConfig struct {
	PrimaryBackend     string   `json:"primary_backend"`  // "piper"
	FallbackBackend    string   `json:"fallback_backend"` // "espeak"
	ModelDir           string   `json:"model_dir"`
	Models             []string `json:"models"`
	ONNXThreads        int      `json:"onnx_threads"`
	ONNXInterOpThreads int      `json:"onnx_interop_threads"`
	UseINT8            bool     `json:"use_int8"`
	MaxConcurrent      int      `json:"max_concurrent"`
	DefaultLanguage    string   `json:"default_language"`
	DefaultSpeaker     string   `json:"default_speaker"`
	SampleRate         int      `json:"sample_rate"`
	Seed               int64    `json:"seed"` // Deterministic seed
}

// AudioConfig defines audio processing settings.
type AudioConfig struct {
	OutputSampleRates  []int  `json:"output_sample_rates"` // [8000, 16000, 24000, 48000]
	DefaultSampleRate  int    `json:"default_sample_rate"`
	BufferSizeFrames   int    `json:"buffer_size_frames"`
	RingBufferSlots    int    `json:"ring_buffer_slots"`
	ResamplerQuality   string `json:"resampler_quality"`   // "vhq", "hq", "mq", "lq"
	BackpressurePolicy string `json:"backpressure_policy"` // "bounded-reject", "bounded-drop-oldest", "unbounded-warn"
	MaxQueueSize       int    `json:"max_queue_size"`
}

// RTPConfig defines RTP/telephony settings.
type RTPConfig struct {
	Enabled       bool          `json:"enabled"`
	TargetAddr    string        `json:"target_addr"`
	PayloadType   uint8         `json:"payload_type"` // 0 for PCMU
	SSRC          uint32        `json:"ssrc"`
	FrameDuration time.Duration `json:"frame_duration"` // 20ms
	JitterBufMs   int           `json:"jitter_buf_ms"`
	PacingEnabled bool          `json:"pacing_enabled"`
}

// EmbeddingsConfig defines voice embedding settings.
type EmbeddingsConfig struct {
	StorePath        string  `json:"store_path"`
	ModelPath        string  `json:"model_path"`         // ECAPA-TDNN ONNX
	EmbeddingDim     int     `json:"embedding_dim"`      // 192
	MinAudioDuration float64 `json:"min_audio_duration"` // 30s
	MaxAudioDuration float64 `json:"max_audio_duration"` // 120s
	MinSNR           float64 `json:"min_snr"`            // 20dB
	RequiredSR       int     `json:"required_sr"`        // 16000
	EncryptionKey    string  `json:"encryption_key"`     // AES-256 key path
}

// SecurityConfig defines security settings.
type SecurityConfig struct {
	JWTEnabled    bool   `json:"jwt_enabled"`
	JWTSecret     string `json:"jwt_secret"`
	JWTIssuer     string `json:"jwt_issuer"`
	JWTAudience   string `json:"jwt_audience"`
	TLSEnabled    bool   `json:"tls_enabled"`
	AllowInsecure bool   `json:"allow_insecure"` // dev only
}

// LoggingConfig defines logging settings.
type LoggingConfig struct {
	Level       string `json:"level"`        // "debug", "info", "warn", "error"
	Format      string `json:"format"`       // "json", "console"
	Output      string `json:"output"`       // "stdout", "stderr", file path
	SanitizePII bool   `json:"sanitize_pii"` // strip PII from logs
}

// MetricsConfig defines metrics/observability settings.
type MetricsConfig struct {
	Enabled  bool   `json:"enabled"`
	Addr     string `json:"addr"`
	Path     string `json:"path"`
	OTLPAddr string `json:"otlp_addr"`
}

// ResourceConfig defines resource limits.
type ResourceConfig struct {
	MaxMemoryMB   int     `json:"max_memory_mb"`
	MaxCPUPercent float64 `json:"max_cpu_percent"`
	MaxGoroutines int     `json:"max_goroutines"`
	Profile       string  `json:"profile"` // "laptop", "server", "custom"
}

// Load reads configuration from a JSON file.
func Load(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		// Return defaults if no config file
		if os.IsNotExist(err) {
			return DefaultConfig(), nil
		}
		return nil, fmt.Errorf("read config: %w", err)
	}

	cfg := DefaultConfig()
	if err := json.Unmarshal(data, cfg); err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}

	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("validate config: %w", err)
	}

	return cfg, nil
}

// LoadDefault returns the default configuration.
func LoadDefault() (*Config, error) {
	return DefaultConfig(), nil
}

// DefaultConfig returns safe defaults for laptop/low-spec deployment.
func DefaultConfig() *Config {
	return &Config{
		Server: ServerConfig{
			GRPCAddr:      ":50051",
			WebSocketAddr: ":8080",
			HTTPAddr:      ":8081",
			ReadTimeout:   30 * time.Second,
			WriteTimeout:  30 * time.Second,
		},
		TTS: TTSConfig{
			PrimaryBackend:     "piper",
			FallbackBackend:    "espeak",
			ModelDir:           "./models",
			Models:             []string{"en_US-lessac-medium.onnx"},
			ONNXThreads:        4,
			ONNXInterOpThreads: 1,
			UseINT8:            true,
			MaxConcurrent:      4,
			DefaultLanguage:    "en_US",
			DefaultSpeaker:     "default",
			SampleRate:         22050,
			Seed:               42,
		},
		Audio: AudioConfig{
			OutputSampleRates:  []int{8000, 16000, 24000, 48000},
			DefaultSampleRate:  24000,
			BufferSizeFrames:   4096,
			RingBufferSlots:    256,
			ResamplerQuality:   "hq",
			BackpressurePolicy: "bounded-reject",
			MaxQueueSize:       256,
		},
		RTP: RTPConfig{
			Enabled:       false,
			TargetAddr:    "127.0.0.1:5004",
			PayloadType:   0, // PCMU
			SSRC:          0, // auto-generate
			FrameDuration: 20 * time.Millisecond,
			JitterBufMs:   20,
			PacingEnabled: true,
		},
		Embeddings: EmbeddingsConfig{
			StorePath:        "./data/embeddings",
			ModelPath:        "./models/ecapa_tdnn.onnx",
			EmbeddingDim:     192,
			MinAudioDuration: 30.0,
			MaxAudioDuration: 120.0,
			MinSNR:           20.0,
			RequiredSR:       16000,
		},
		Training: TrainingConfig{
			Enabled:          true,
			VenvDir:          "./tools/training_venv",
			DatasetDir:       "./data/training_datasets",
			CheckpointDir:    "./data/checkpoints",
			CustomModelDir:   "./models/voices/custom",
			Epochs:           500,
			BatchSize:        4,
			LearningRate:     0.001,
			ValidationSplit:  0.1,
			MinAudioSec:      5.0,
			MaxAudioSec:      600.0,
			SegmentLengthSec: 8.0,
			SampleRate:       22050,
			NumWorkers:       2,
			QualityTarget:    80.0,
			MaxTrainingHours: 12.0,
			AutoDownload:     true,
			BaseModel:        "auto",
			UseGPU:           false,
		},
		Security: SecurityConfig{
			JWTEnabled:    false,
			JWTIssuer:     "tts-engine",
			JWTAudience:   "tts-api",
			AllowInsecure: true, // dev default
		},
		Logging: LoggingConfig{
			Level:       "info",
			Format:      "json",
			Output:      "stdout",
			SanitizePII: true,
		},
		Metrics: MetricsConfig{
			Enabled: true,
			Addr:    ":9090",
			Path:    "/metrics",
		},
		Resources: ResourceConfig{
			MaxMemoryMB:   2048,
			MaxCPUPercent: 80.0,
			MaxGoroutines: 1000,
			Profile:       "laptop",
		},
	}
}

// Validate checks configuration consistency.
func (c *Config) Validate() error {
	if c.TTS.ONNXThreads < 1 {
		return fmt.Errorf("onnx_threads must be >= 1")
	}
	if c.Audio.MaxQueueSize < 1 {
		return fmt.Errorf("max_queue_size must be >= 1")
	}
	if c.TTS.MaxConcurrent < 1 {
		return fmt.Errorf("max_concurrent must be >= 1")
	}
	switch c.Audio.BackpressurePolicy {
	case "bounded-reject", "bounded-drop-oldest", "unbounded-warn":
		// valid
	default:
		return fmt.Errorf("invalid backpressure_policy: %s", c.Audio.BackpressurePolicy)
	}
	return nil
}
