// Package metrics provides Prometheus metrics and OpenTelemetry integration.
package metrics

import (
	"fmt"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tts-engine/tts-engine/internal/config"
)

// Metrics collects and exposes TTS-Engine metrics.
type Metrics struct {
	cfg config.MetricsConfig

	// Counters
	requestsTotal map[string]*atomic.Int64
	requestsMu    sync.RWMutex

	// Histograms (simplified - in production use prometheus client)
	synthesisLatencies []time.Duration
	latencyMu          sync.Mutex

	// Gauges
	wsConnections atomic.Int64
	queueSize     atomic.Int64
	activeInfer   atomic.Int64
}

// New creates a new Metrics instance.
func New(cfg config.MetricsConfig) *Metrics {
	return &Metrics{
		cfg:           cfg,
		requestsTotal: make(map[string]*atomic.Int64),
	}
}

// Serve starts the metrics HTTP server.
func (m *Metrics) Serve(addr, path string) {
	mux := http.NewServeMux()
	mux.HandleFunc(path, m.handleMetrics)
	http.ListenAndServe(addr, mux)
}

func (m *Metrics) handleMetrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")

	// Prometheus text format
	m.latencyMu.Lock()
	latencies := make([]time.Duration, len(m.synthesisLatencies))
	copy(latencies, m.synthesisLatencies)
	m.latencyMu.Unlock()

	p50, p95, p99 := calculatePercentiles(latencies)

	fmt.Fprintf(w, "# HELP tts_synthesis_latency_seconds TTS synthesis latency\n")
	fmt.Fprintf(w, "# TYPE tts_synthesis_latency_seconds summary\n")
	fmt.Fprintf(w, "tts_synthesis_latency_seconds{quantile=\"0.5\"} %f\n", p50.Seconds())
	fmt.Fprintf(w, "tts_synthesis_latency_seconds{quantile=\"0.95\"} %f\n", p95.Seconds())
	fmt.Fprintf(w, "tts_synthesis_latency_seconds{quantile=\"0.99\"} %f\n", p99.Seconds())

	fmt.Fprintf(w, "# HELP tts_ws_connections Active WebSocket connections\n")
	fmt.Fprintf(w, "# TYPE tts_ws_connections gauge\n")
	fmt.Fprintf(w, "tts_ws_connections %d\n", m.wsConnections.Load())

	fmt.Fprintf(w, "# HELP tts_queue_size Current request queue size\n")
	fmt.Fprintf(w, "# TYPE tts_queue_size gauge\n")
	fmt.Fprintf(w, "tts_queue_size %d\n", m.queueSize.Load())

	fmt.Fprintf(w, "# HELP tts_active_inferences Active inference operations\n")
	fmt.Fprintf(w, "# TYPE tts_active_inferences gauge\n")
	fmt.Fprintf(w, "tts_active_inferences %d\n", m.activeInfer.Load())

	m.requestsMu.RLock()
	for key, counter := range m.requestsTotal {
		fmt.Fprintf(w, "tts_requests_total{endpoint=\"%s\"} %d\n", key, counter.Load())
	}
	m.requestsMu.RUnlock()
}

// RecordSynthesisLatency records a synthesis latency measurement.
func (m *Metrics) RecordSynthesisLatency(d time.Duration) {
	m.latencyMu.Lock()
	m.synthesisLatencies = append(m.synthesisLatencies, d)
	// Keep last 10000 samples
	if len(m.synthesisLatencies) > 10000 {
		m.synthesisLatencies = m.synthesisLatencies[len(m.synthesisLatencies)-10000:]
	}
	m.latencyMu.Unlock()
}

// IncrementRequestCount increments the request counter.
func (m *Metrics) IncrementRequestCount(transport, method string) {
	key := transport + "_" + method
	m.requestsMu.RLock()
	counter, ok := m.requestsTotal[key]
	m.requestsMu.RUnlock()

	if !ok {
		m.requestsMu.Lock()
		counter, ok = m.requestsTotal[key]
		if !ok {
			counter = &atomic.Int64{}
			m.requestsTotal[key] = counter
		}
		m.requestsMu.Unlock()
	}

	counter.Add(1)
}

// IncrementWSConnections increments WebSocket connection count.
func (m *Metrics) IncrementWSConnections() {
	m.wsConnections.Add(1)
}

// DecrementWSConnections decrements WebSocket connection count.
func (m *Metrics) DecrementWSConnections() {
	m.wsConnections.Add(-1)
}

// SetQueueSize sets the current queue size.
func (m *Metrics) SetQueueSize(size int64) {
	m.queueSize.Store(size)
}

// IncrementActiveInferences increments active inference count.
func (m *Metrics) IncrementActiveInferences() {
	m.activeInfer.Add(1)
}

// DecrementActiveInferences decrements active inference count.
func (m *Metrics) DecrementActiveInferences() {
	m.activeInfer.Add(-1)
}

func calculatePercentiles(durations []time.Duration) (p50, p95, p99 time.Duration) {
	if len(durations) == 0 {
		return 0, 0, 0
	}

	sorted := make([]time.Duration, len(durations))
	copy(sorted, durations)

	// Insertion sort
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
	p95 = sorted[n*95/100]
	if n > 1 {
		p99 = sorted[n*99/100]
	} else {
		p99 = sorted[n-1]
	}

	return p50, p95, p99
}
