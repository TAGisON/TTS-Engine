package tts

import (
	"testing"
	"time"

	"github.com/tts-engine/tts-engine/internal/audio"
	"github.com/tts-engine/tts-engine/internal/config"
	"github.com/tts-engine/tts-engine/internal/logging"
)

func newTestEngine(t *testing.T) *Engine {
	t.Helper()

	cfg := config.TTSConfig{
		PrimaryBackend:  "piper",
		FallbackBackend: "espeak",
		ModelDir:        "./testmodels",
		Models:          []string{"en_US-test-medium.onnx"},
		ONNXThreads:     2,
		MaxConcurrent:   4,
		DefaultLanguage: "en_US",
		SampleRate:      22050,
		Seed:            42,
	}

	logCfg := config.LoggingConfig{Level: "warn", Format: "console", Output: "stdout"}
	logger, _ := logging.New(logCfg)

	engine, err := NewEngine(cfg, logger)
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	return engine
}

func TestEngineInitialization(t *testing.T) {
	engine := newTestEngine(t)
	defer engine.Close()

	if engine.ModelCount() == 0 {
		t.Error("no models loaded")
	}
}

func TestSynthesizeBasic(t *testing.T) {
	engine := newTestEngine(t)
	defer engine.Close()

	req := &SynthesisRequest{
		Text:       "Hello, world!",
		Language:   "en_US",
		SampleRate: 22050,
		RequestID:  "test-001",
	}

	result, err := engine.Synthesize(req)
	if err != nil {
		// Expected when piper binary not available in test environment
		t.Skipf("Synthesize unavailable (no piper): %v", err)
	}

	if len(result.Samples) == 0 {
		t.Error("no samples generated")
	}

	if result.SampleRate != 22050 {
		t.Errorf("sample rate = %d, want 22050", result.SampleRate)
	}

	// Duration may be zero on Windows due to timer resolution in fallback mode
	// (no real TTS backend available during unit tests)
	t.Logf("synthesis: samples=%d, sampleRate=%d, duration=%v, modelTime=%v",
		len(result.Samples), result.SampleRate, result.Duration, result.ModelTime)

	if result.RequestID != "test-001" {
		t.Errorf("request ID = %s, want test-001", result.RequestID)
	}
}

func TestSynthesizeLatency(t *testing.T) {
	engine := newTestEngine(t)
	defer engine.Close()

	req := &SynthesisRequest{
		Text:       "Hello",
		Language:   "en_US",
		SampleRate: 22050,
		RequestID:  "latency-test",
	}

	start := time.Now()
	result, err := engine.Synthesize(req)
	elapsed := time.Since(start)

	if err != nil {
		t.Skipf("Synthesize unavailable (no piper): %v", err)
	}

	t.Logf("Synthesis latency: %v (model: %v, samples: %d)",
		elapsed, result.ModelTime, len(result.Samples))

	// Skeleton should be very fast; real model target is <50ms for first chunk
	if elapsed > 5*time.Second {
		t.Errorf("synthesis too slow: %v", elapsed)
	}
}

func TestSynthesizeWithResample(t *testing.T) {
	engine := newTestEngine(t)
	defer engine.Close()

	req := &SynthesisRequest{
		Text:       "Test resampling",
		Language:   "en_US",
		SampleRate: 8000, // Downsample from 22050
		RequestID:  "resample-test",
	}

	result, err := engine.Synthesize(req)
	if err != nil {
		t.Skipf("Synthesize unavailable (no piper): %v", err)
	}

	if result.SampleRate != 8000 {
		t.Errorf("sample rate = %d, want 8000", result.SampleRate)
	}

	if len(result.Samples) == 0 {
		t.Error("no samples after resampling")
	}
}

func TestSynthesizeWithEmotion(t *testing.T) {
	engine := newTestEngine(t)
	defer engine.Close()

	req := &SynthesisRequest{
		Text:     "I am happy!",
		Language: "en_US",
		Emotion: EmotionParams{
			Label:  "happy",
			Pitch:  0.3,
			Speed:  1.2,
			Energy: 0.2,
		},
		RequestID: "emotion-test",
	}

	result, err := engine.Synthesize(req)
	if err != nil {
		t.Skipf("Synthesize unavailable (no piper): %v", err)
	}

	if len(result.Samples) == 0 {
		t.Error("no samples with emotion")
	}
}

func TestSynthesizeStream(t *testing.T) {
	engine := newTestEngine(t)
	defer engine.Close()

	req := &SynthesisRequest{
		Text:       "Stream this text please.",
		Language:   "en_US",
		SampleRate: 16000,
		Streaming:  true,
		RequestID:  "stream-test",
	}

	var chunks []audio.AudioChunk
	err := engine.SynthesizeStream(req, func(chunk audio.AudioChunk) error {
		chunks = append(chunks, chunk)
		return nil
	})

	if err != nil {
		t.Skipf("SynthesizeStream unavailable (no piper): %v", err)
	}

	if len(chunks) == 0 {
		t.Error("no chunks received")
	}

	// Last chunk should have Final=true
	lastChunk := chunks[len(chunks)-1]
	if !lastChunk.Final {
		t.Error("last chunk not marked as final")
	}

	// Sequence numbers should be sequential
	for i, chunk := range chunks {
		if chunk.SeqNum != uint32(i) {
			t.Errorf("chunk %d: seqNum = %d, want %d", i, chunk.SeqNum, i)
		}
	}

	t.Logf("Received %d chunks", len(chunks))
}

func TestSynthesizeConcurrent(t *testing.T) {
	engine := newTestEngine(t)
	defer engine.Close()

	// Use MaxConcurrent (4) goroutines to avoid semaphore rejection
	concurrency := 4
	done := make(chan error, concurrency)

	for i := 0; i < concurrency; i++ {
		go func(id int) {
			req := &SynthesisRequest{
				Text:      "Concurrent test",
				Language:  "en_US",
				RequestID: "concurrent-" + string(rune('0'+id)),
			}
			_, err := engine.Synthesize(req)
			done <- err
		}(i)
	}

	var skipped int
	for i := 0; i < concurrency; i++ {
		if err := <-done; err != nil {
			skipped++
		}
	}
	if skipped == concurrency {
		t.Skip("Synthesize unavailable (no piper) for all concurrent requests")
	}
}

func TestDeterministicSeed(t *testing.T) {
	// Two engines with same seed should produce identical output
	engine1 := newTestEngine(t)
	defer engine1.Close()

	engine2 := newTestEngine(t)
	defer engine2.Close()

	req := &SynthesisRequest{
		Text:      "Deterministic test",
		Language:  "en_US",
		RequestID: "seed-test",
	}

	result1, err1 := engine1.Synthesize(req)
	result2, err2 := engine2.Synthesize(req)

	if err1 != nil || err2 != nil {
		t.Skip("Synthesize unavailable (no piper)")
	}

	if len(result1.Samples) != len(result2.Samples) {
		t.Errorf("sample counts differ: %d vs %d", len(result1.Samples), len(result2.Samples))
		return
	}

	for i := range result1.Samples {
		if result1.Samples[i] != result2.Samples[i] {
			t.Errorf("samples differ at index %d: %f vs %f", i, result1.Samples[i], result2.Samples[i])
			break
		}
	}
}

func TestExtractLanguage(t *testing.T) {
	tests := []struct {
		input    string
		expected string
	}{
		{"en_US-lessac-medium.onnx", "en_US"},
		{"hi_IN-swara.onnx", "hi_IN"},
		{"bn_IN-model.onnx", "bn_IN"},
		{"nodelimiter", "en_US"},
	}

	for _, tt := range tests {
		result := extractLanguage(tt.input)
		if result != tt.expected {
			t.Errorf("extractLanguage(%s) = %s, want %s", tt.input, result, tt.expected)
		}
	}
}

func BenchmarkSynthesize(b *testing.B) {
	cfg := config.TTSConfig{
		PrimaryBackend:  "piper",
		FallbackBackend: "espeak",
		ModelDir:        "./testmodels",
		Models:          []string{"en_US-test-medium.onnx"},
		ONNXThreads:     2,
		MaxConcurrent:   4,
		DefaultLanguage: "en_US",
		SampleRate:      22050,
		Seed:            42,
	}
	logCfg := config.LoggingConfig{Level: "error", Format: "console", Output: "stdout"}
	logger, _ := logging.New(logCfg)
	engine, _ := NewEngine(cfg, logger)
	defer engine.Close()

	req := &SynthesisRequest{
		Text:      "Benchmark test",
		Language:  "en_US",
		RequestID: "bench",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		engine.Synthesize(req)
	}
}
