package config

import (
	"encoding/json"
	"os"
	"testing"
)

func TestDefaultConfig(t *testing.T) {
	cfg := DefaultConfig()

	if cfg == nil {
		t.Fatal("DefaultConfig returned nil")
	}

	if err := cfg.Validate(); err != nil {
		t.Errorf("default config validation failed: %v", err)
	}

	if cfg.Server.GRPCAddr == "" {
		t.Error("gRPC addr is empty")
	}

	if cfg.TTS.MaxConcurrent < 1 {
		t.Error("max_concurrent must be >= 1")
	}

	if cfg.Audio.MaxQueueSize < 1 {
		t.Error("max_queue_size must be >= 1")
	}
}

func TestConfigValidation(t *testing.T) {
	tests := []struct {
		name      string
		modify    func(*Config)
		wantError bool
	}{
		{
			name:      "valid_default",
			modify:    func(c *Config) {},
			wantError: false,
		},
		{
			name:      "invalid_onnx_threads",
			modify:    func(c *Config) { c.TTS.ONNXThreads = 0 },
			wantError: true,
		},
		{
			name:      "invalid_queue_size",
			modify:    func(c *Config) { c.Audio.MaxQueueSize = 0 },
			wantError: true,
		},
		{
			name:      "invalid_backpressure",
			modify:    func(c *Config) { c.Audio.BackpressurePolicy = "invalid" },
			wantError: true,
		},
		{
			name:      "valid_bounded_reject",
			modify:    func(c *Config) { c.Audio.BackpressurePolicy = "bounded-reject" },
			wantError: false,
		},
		{
			name:      "valid_drop_oldest",
			modify:    func(c *Config) { c.Audio.BackpressurePolicy = "bounded-drop-oldest" },
			wantError: false,
		},
		{
			name:      "valid_unbounded",
			modify:    func(c *Config) { c.Audio.BackpressurePolicy = "unbounded-warn" },
			wantError: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DefaultConfig()
			tt.modify(cfg)
			err := cfg.Validate()
			if (err != nil) != tt.wantError {
				t.Errorf("Validate() error = %v, wantError %v", err, tt.wantError)
			}
		})
	}
}

func TestLoadConfig(t *testing.T) {
	// Write a test config file
	cfg := DefaultConfig()
	cfg.Server.GRPCAddr = ":60051"
	cfg.TTS.MaxConcurrent = 8

	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}

	tmpFile := t.TempDir() + "/test_config.json"
	if err := os.WriteFile(tmpFile, data, 0644); err != nil {
		t.Fatal(err)
	}

	loaded, err := Load(tmpFile)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}

	if loaded.Server.GRPCAddr != ":60051" {
		t.Errorf("GRPCAddr = %s, want :60051", loaded.Server.GRPCAddr)
	}

	if loaded.TTS.MaxConcurrent != 8 {
		t.Errorf("MaxConcurrent = %d, want 8", loaded.TTS.MaxConcurrent)
	}
}

func TestLoadMissingConfig(t *testing.T) {
	cfg, err := Load("/nonexistent/config.json")
	if err != nil {
		t.Fatalf("Load should return defaults for missing file, got error: %v", err)
	}

	if cfg == nil {
		t.Fatal("Load returned nil config")
	}
}

func TestResourceProfiles(t *testing.T) {
	cfg := DefaultConfig()

	if cfg.Resources.Profile != "laptop" {
		t.Errorf("default profile = %s, want 'laptop'", cfg.Resources.Profile)
	}

	if cfg.Resources.MaxMemoryMB < 512 {
		t.Error("laptop profile memory too low")
	}

	if cfg.Resources.MaxCPUPercent > 100 {
		t.Error("CPU percent > 100")
	}
}
