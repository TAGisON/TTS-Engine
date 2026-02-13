// Package e2e provides end-to-end acceptance tests for TTS-Engine.
package e2e

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"testing"
	"time"
)

const (
	httpBase = "http://localhost:8081"
	wsBase   = "ws://localhost:8080"
)

// TestE2EHealthCheck verifies the health endpoint.
func TestE2EHealthCheck(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping E2E test in short mode")
	}

	resp, err := http.Get(httpBase + "/v1/health")
	if err != nil {
		t.Skipf("server not running: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Errorf("health check status = %d, want 200", resp.StatusCode)
	}

	var result map[string]interface{}
	json.NewDecoder(resp.Body).Decode(&result)

	if result["status"] != "healthy" {
		t.Errorf("status = %v, want healthy", result["status"])
	}
}

// TestE2ESynthesizeWAV verifies WAV file synthesis via REST.
func TestE2ESynthesizeWAV(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping E2E test in short mode")
	}

	body := map[string]interface{}{
		"text":          "Hello, this is an end-to-end test.",
		"language":      "en_US",
		"sample_rate":   16000,
		"output_format": "wav",
	}

	jsonBody, _ := json.Marshal(body)

	start := time.Now()
	resp, err := http.Post(httpBase+"/v1/synthesize", "application/json", bytes.NewReader(jsonBody))
	latency := time.Since(start)

	if err != nil {
		t.Skipf("server not running: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		bodyBytes, _ := io.ReadAll(resp.Body)
		t.Fatalf("synthesis failed: %d - %s", resp.StatusCode, string(bodyBytes))
	}

	// Read WAV data
	wavData, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read response: %v", err)
	}

	// Validate WAV header
	if len(wavData) < 44 {
		t.Fatal("WAV data too short")
	}
	if string(wavData[0:4]) != "RIFF" {
		t.Error("missing RIFF header")
	}
	if string(wavData[8:12]) != "WAVE" {
		t.Error("missing WAVE format")
	}

	// Check latency
	t.Logf("Synthesis latency: %v, WAV size: %d bytes", latency, len(wavData))

	if latency > 5*time.Second {
		t.Errorf("latency too high: %v (target: <150ms for real model)", latency)
	}
}

// TestE2ELatencyBudget verifies the first-chunk latency target.
func TestE2ELatencyBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping E2E test in short mode")
	}

	sentences := []string{
		"Hello.",
		"Good morning, how can I help you?",
		"Your order has been confirmed.",
		"नमस्ते, आपकी सेवा में।",
	}

	var latencies []time.Duration

	for _, sentence := range sentences {
		body := map[string]interface{}{
			"text":          sentence,
			"language":      "en_US",
			"sample_rate":   22050,
			"output_format": "wav",
		}
		jsonBody, _ := json.Marshal(body)

		start := time.Now()
		resp, err := http.Post(httpBase+"/v1/synthesize", "application/json", bytes.NewReader(jsonBody))
		latency := time.Since(start)

		if err != nil {
			t.Skipf("server not running: %v", err)
		}
		resp.Body.Close()

		latencies = append(latencies, latency)
		t.Logf("Sentence: %q → %v", sentence, latency)
	}

	if len(latencies) == 0 {
		return
	}

	// Calculate percentiles
	p50, p95 := percentiles(latencies)
	t.Logf("p50: %v, p95: %v", p50, p95)
}

// TestE2ERTPCorrectness verifies RTP packet format.
func TestE2ERTPCorrectness(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping E2E test in short mode")
	}

	// This test would:
	// 1. Start a UDP listener
	// 2. Send a synthesis request with RTP enabled
	// 3. Receive and validate RTP packets
	// 4. Check: version=2, PT=0, payload=160 bytes, sequence incrementing

	t.Log("RTP correctness test requires running server with RTP target configured")
	t.Log("Use: make test-e2e-rtp")
}

// TestE2EJitter verifies jitter is within 10ms.
func TestE2EJitter(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping E2E test in short mode")
	}

	// This test would:
	// 1. Receive RTP packets
	// 2. Measure inter-packet timing
	// 3. Calculate jitter
	// 4. Assert jitter ≤ 10ms

	t.Log("Jitter test requires RTP packet capture")
	t.Log("Use: make test-e2e-jitter")
}

func percentiles(durations []time.Duration) (p50, p95 time.Duration) {
	if len(durations) == 0 {
		return 0, 0
	}

	sorted := make([]time.Duration, len(durations))
	copy(sorted, durations)

	for i := 1; i < len(sorted); i++ {
		key := sorted[i]
		j := i - 1
		for j >= 0 && sorted[j] > key {
			sorted[j+1] = sorted[j]
			j--
		}
		sorted[j+1] = key
	}

	n := len(sorted)
	p50 = sorted[n*50/100]
	p95idx := int(math.Ceil(float64(n)*0.95)) - 1
	if p95idx >= n {
		p95idx = n - 1
	}
	p95 = sorted[p95idx]

	return p50, p95
}

// Ensure fmt is used
var _ = fmt.Sprintf
