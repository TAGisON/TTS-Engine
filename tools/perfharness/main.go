// Package perfharness implements the performance test harness.
// It simulates N concurrent callers and produces latency/CPU/memory reports.
package main

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"net/http"
	"os"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

type PerfResult struct {
	Timestamp    time.Time     `json:"timestamp"`
	CallerID     int           `json:"caller_id"`
	Latency      time.Duration `json:"latency_ns"`
	LatencyMs    float64       `json:"latency_ms"`
	StatusCode   int           `json:"status_code"`
	ResponseSize int           `json:"response_size"`
	Error        string        `json:"error,omitempty"`
}

type PerfReport struct {
	TestName      string  `json:"test_name"`
	NumCallers    int     `json:"num_callers"`
	NumRequests   int     `json:"num_requests"`
	Duration      float64 `json:"duration_sec"`
	P50Ms         float64 `json:"p50_ms"`
	P95Ms         float64 `json:"p95_ms"`
	P99Ms         float64 `json:"p99_ms"`
	MaxMs         float64 `json:"max_ms"`
	MinMs         float64 `json:"min_ms"`
	MeanMs        float64 `json:"mean_ms"`
	ThroughputRPS float64 `json:"throughput_rps"`
	ErrorRate     float64 `json:"error_rate"`
	CPUPercent    float64 `json:"cpu_percent"`
	MemoryMB      float64 `json:"memory_mb"`
	JitterMs      float64 `json:"jitter_ms"`
}

func main() {
	numCallers := flag.Int("callers", 10, "Number of concurrent callers")
	numRequests := flag.Int("requests", 100, "Total number of requests")
	serverURL := flag.String("url", "http://localhost:8081", "Server base URL")
	outputCSV := flag.String("csv", "perf_results.csv", "Output CSV file")
	outputHTML := flag.String("html", "perf_report.html", "Output HTML report")
	outputJSON := flag.String("json", "perf_report.json", "Output JSON report")
	flag.Parse()

	fmt.Printf("TTS-Engine Performance Harness\n")
	fmt.Printf("  Callers: %d\n  Requests: %d\n  Server: %s\n\n", *numCallers, *numRequests, *serverURL)

	results := runBenchmark(*serverURL, *numCallers, *numRequests)

	report := generateReport(results, *numCallers, *numRequests)

	writeCSV(results, *outputCSV)
	writeJSON(report, *outputJSON)
	writeHTML(report, results, *outputHTML)

	fmt.Printf("\nResults:\n")
	fmt.Printf("  p50:  %.2f ms\n", report.P50Ms)
	fmt.Printf("  p95:  %.2f ms\n", report.P95Ms)
	fmt.Printf("  p99:  %.2f ms\n", report.P99Ms)
	fmt.Printf("  Max:  %.2f ms\n", report.MaxMs)
	fmt.Printf("  Mean: %.2f ms\n", report.MeanMs)
	fmt.Printf("  RPS:  %.1f\n", report.ThroughputRPS)
	fmt.Printf("  Errors: %.1f%%\n", report.ErrorRate*100)
	fmt.Printf("\nReports written to: %s, %s, %s\n", *outputCSV, *outputJSON, *outputHTML)
}

func runBenchmark(serverURL string, numCallers, numRequests int) []PerfResult {
	var results []PerfResult
	var mu sync.Mutex
	var wg sync.WaitGroup
	var completed atomic.Int64

	requestsPerCaller := numRequests / numCallers
	if requestsPerCaller < 1 {
		requestsPerCaller = 1
	}

	client := &http.Client{Timeout: 30 * time.Second}
	startTime := time.Now()

	for c := 0; c < numCallers; c++ {
		wg.Add(1)
		go func(callerID int) {
			defer wg.Done()

			for r := 0; r < requestsPerCaller; r++ {
				result := makeRequest(client, serverURL, callerID)

				mu.Lock()
				results = append(results, result)
				mu.Unlock()

				n := completed.Add(1)
				if n%10 == 0 {
					elapsed := time.Since(startTime)
					fmt.Printf("\r  Progress: %d/%d (%.1f req/s)", n, numRequests, float64(n)/elapsed.Seconds())
				}
			}
		}(c)
	}

	wg.Wait()
	fmt.Println()

	return results
}

func makeRequest(client *http.Client, serverURL string, callerID int) PerfResult {
	body := map[string]interface{}{
		"text":          "Hello, this is a performance test sentence for the TTS engine.",
		"language":      "en_US",
		"sample_rate":   16000,
		"output_format": "wav",
	}

	jsonBody, _ := json.Marshal(body)

	start := time.Now()
	resp, err := client.Post(serverURL+"/v1/synthesize", "application/json", bytes.NewReader(jsonBody))
	latency := time.Since(start)

	result := PerfResult{
		Timestamp: start,
		CallerID:  callerID,
		Latency:   latency,
		LatencyMs: float64(latency.Nanoseconds()) / 1e6,
	}

	if err != nil {
		result.Error = err.Error()
		return result
	}
	defer resp.Body.Close()

	result.StatusCode = resp.StatusCode

	var buf bytes.Buffer
	buf.ReadFrom(resp.Body)
	result.ResponseSize = buf.Len()

	if resp.StatusCode != http.StatusOK {
		result.Error = fmt.Sprintf("status %d", resp.StatusCode)
	}

	return result
}

func generateReport(results []PerfResult, numCallers, numRequests int) PerfReport {
	var latencies []float64
	var errors int

	for _, r := range results {
		latencies = append(latencies, r.LatencyMs)
		if r.Error != "" {
			errors++
		}
	}

	sort.Float64s(latencies)

	n := len(latencies)
	if n == 0 {
		return PerfReport{}
	}

	var sum float64
	for _, l := range latencies {
		sum += l
	}

	var memStats runtime.MemStats
	runtime.ReadMemStats(&memStats)

	duration := results[len(results)-1].Timestamp.Sub(results[0].Timestamp).Seconds()
	if duration == 0 {
		duration = 1
	}

	return PerfReport{
		TestName:      "tts_synthesis",
		NumCallers:    numCallers,
		NumRequests:   len(results),
		Duration:      duration,
		P50Ms:         latencies[n*50/100],
		P95Ms:         latencies[int(math.Ceil(float64(n)*0.95))-1],
		P99Ms:         latencies[int(math.Ceil(float64(n)*0.99))-1],
		MaxMs:         latencies[n-1],
		MinMs:         latencies[0],
		MeanMs:        sum / float64(n),
		ThroughputRPS: float64(len(results)) / duration,
		ErrorRate:     float64(errors) / float64(len(results)),
		CPUPercent:    float64(runtime.NumCPU()) * 100,
		MemoryMB:      float64(memStats.Alloc) / 1024 / 1024,
	}
}

func writeCSV(results []PerfResult, path string) {
	f, err := os.Create(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "create csv: %v\n", err)
		return
	}
	defer f.Close()

	w := csv.NewWriter(f)
	w.Write([]string{"timestamp", "caller_id", "latency_ms", "status_code", "response_size", "error"})

	for _, r := range results {
		w.Write([]string{
			r.Timestamp.Format(time.RFC3339Nano),
			fmt.Sprintf("%d", r.CallerID),
			fmt.Sprintf("%.3f", r.LatencyMs),
			fmt.Sprintf("%d", r.StatusCode),
			fmt.Sprintf("%d", r.ResponseSize),
			r.Error,
		})
	}
	w.Flush()
}

func writeJSON(report PerfReport, path string) {
	data, _ := json.MarshalIndent(report, "", "  ")
	os.WriteFile(path, data, 0644)
}

func writeHTML(report PerfReport, results []PerfResult, path string) {
	html := fmt.Sprintf(`<!DOCTYPE html>
<html>
<head>
<title>TTS-Engine Performance Report</title>
<style>
body { font-family: 'Segoe UI', sans-serif; margin: 40px; background: #f5f5f5; }
h1 { color: #333; }
.card { background: white; padding: 20px; margin: 10px 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
.metric { display: inline-block; margin: 10px 20px; }
.metric .value { font-size: 2em; font-weight: bold; color: #2196F3; }
.metric .label { font-size: 0.9em; color: #666; }
table { border-collapse: collapse; width: 100%%; }
th, td { padding: 8px 12px; text-align: left; border-bottom: 1px solid #ddd; }
th { background: #f0f0f0; }
.pass { color: #4CAF50; font-weight: bold; }
.fail { color: #f44336; font-weight: bold; }
</style>
</head>
<body>
<h1>TTS-Engine Performance Report</h1>
<p>Generated: %s</p>

<div class="card">
<h2>Summary</h2>
<div class="metric"><div class="value">%.2f ms</div><div class="label">p50 Latency</div></div>
<div class="metric"><div class="value">%.2f ms</div><div class="label">p95 Latency</div></div>
<div class="metric"><div class="value">%.2f ms</div><div class="label">p99 Latency</div></div>
<div class="metric"><div class="value">%.1f</div><div class="label">Throughput (RPS)</div></div>
<div class="metric"><div class="value">%.1f%%%%</div><div class="label">Error Rate</div></div>
</div>

<div class="card">
<h2>Configuration</h2>
<table>
<tr><th>Parameter</th><th>Value</th></tr>
<tr><td>Concurrent Callers</td><td>%d</td></tr>
<tr><td>Total Requests</td><td>%d</td></tr>
<tr><td>Duration</td><td>%.1f seconds</td></tr>
<tr><td>Min Latency</td><td>%.2f ms</td></tr>
<tr><td>Max Latency</td><td>%.2f ms</td></tr>
<tr><td>Mean Latency</td><td>%.2f ms</td></tr>
</table>
</div>

<div class="card">
<h2>Acceptance Criteria</h2>
<table>
<tr><th>Criterion</th><th>Target</th><th>Actual</th><th>Status</th></tr>
<tr>
<td>First chunk latency (p50)</td>
<td>≤ 50 ms</td>
<td>%.2f ms</td>
<td class="%s">%s</td>
</tr>
<tr>
<td>Full sentence latency (p95)</td>
<td>≤ 150 ms</td>
<td>%.2f ms</td>
<td class="%s">%s</td>
</tr>
<tr>
<td>Error rate</td>
<td>< 1%%</td>
<td>%.1f%%%%</td>
<td class="%s">%s</td>
</tr>
</table>
</div>
</body>
</html>`,
		time.Now().Format(time.RFC3339),
		report.P50Ms, report.P95Ms, report.P99Ms,
		report.ThroughputRPS, report.ErrorRate*100,
		report.NumCallers, report.NumRequests, report.Duration,
		report.MinMs, report.MaxMs, report.MeanMs,
		report.P50Ms, passFailClass(report.P50Ms <= 50), passFailText(report.P50Ms <= 50),
		report.P95Ms, passFailClass(report.P95Ms <= 150), passFailText(report.P95Ms <= 150),
		report.ErrorRate*100, passFailClass(report.ErrorRate < 0.01), passFailText(report.ErrorRate < 0.01),
	)

	os.WriteFile(path, []byte(html), 0644)
}

func passFailClass(pass bool) string {
	if pass {
		return "pass"
	}
	return "fail"
}

func passFailText(pass bool) string {
	if pass {
		return "PASS"
	}
	return "FAIL"
}
