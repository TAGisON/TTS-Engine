// Package tts — chunked_synthesizer.go implements chunk-based text processing.
// Splits long text into sentences/chunks, synthesizes each independently,
// and provides progressive results via callback or channel.
// This enables real-time streaming for long text inputs.
package tts

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/tts-engine/tts-engine/internal/logging"
)

// ChunkedSynthesizer handles chunk-based synthesis for long text.
type ChunkedSynthesizer struct {
	router       *LanguageRouter
	preprocessor *TextPreprocessor
	paceCtrl     *PaceController
	maxChunkSize int
	logger       *logging.Logger
}

// ChunkResult represents the synthesis result for a single chunk.
type ChunkResult struct {
	Index      int           `json:"index"`
	Total      int           `json:"total"`
	Text       string        `json:"text"`
	Samples    []float32     `json:"-"`
	SampleRate int           `json:"sample_rate"`
	Duration   time.Duration `json:"duration_ms"`
	Backend    string        `json:"backend"`
	Error      error         `json:"error,omitempty"`
}

// ChunkProgress provides progress information during chunked synthesis.
type ChunkProgress struct {
	ChunksTotal     int     `json:"chunks_total"`
	ChunksCompleted int     `json:"chunks_completed"`
	ChunksFailed    int     `json:"chunks_failed"`
	ProgressPercent float64 `json:"progress_percent"`
	CurrentChunk    int     `json:"current_chunk"`
	ElapsedMS       int64   `json:"elapsed_ms"`
	EstimatedMS     int64   `json:"estimated_ms"`
}

// NewChunkedSynthesizer creates a chunked synthesizer.
func NewChunkedSynthesizer(router *LanguageRouter, maxChunkSize int, logger *logging.Logger) *ChunkedSynthesizer {
	if maxChunkSize <= 0 {
		maxChunkSize = 500
	}

	return &ChunkedSynthesizer{
		router:       router,
		preprocessor: NewTextPreprocessor(),
		paceCtrl:     DefaultPaceController(),
		maxChunkSize: maxChunkSize,
		logger:       logger.WithComponent("chunked-synth"),
	}
}

// SynthesizeStreaming processes text in chunks and sends results progressively.
// Results are sent in order via the returned channel.
func (cs *ChunkedSynthesizer) SynthesizeStreaming(ctx context.Context, req *BackendRequest) (<-chan *ChunkResult, <-chan *ChunkProgress) {
	resultCh := make(chan *ChunkResult, 10)
	progressCh := make(chan *ChunkProgress, 10)

	go func() {
		defer close(resultCh)
		defer close(progressCh)

		start := time.Now()

		// Split text into chunks
		chunks := cs.preprocessor.SplitChunks(req.Text, cs.maxChunkSize)
		totalChunks := len(chunks)

		if totalChunks == 0 {
			return
		}

		cs.logger.Info("starting chunked synthesis",
			"total_chunks", totalChunks, "total_chars", len(req.Text),
			"language", req.Language, "request_id", req.RequestID)

		completedChunks := 0
		failedChunks := 0

		for i, chunkText := range chunks {
			// Check context cancellation
			select {
			case <-ctx.Done():
				cs.logger.Warn("chunked synthesis cancelled",
					"completed", completedChunks, "total", totalChunks,
					"request_id", req.RequestID)
				return
			default:
			}

			// Create chunk-specific request
			chunkReq := &BackendRequest{
				Text:            chunkText,
				Language:        req.Language,
				VoiceID:         req.VoiceID,
				Speed:           req.Speed,
				SampleRate:      req.SampleRate,
				RequestID:       fmt.Sprintf("%s-chunk%d", req.RequestID, i),
				EmotionLabel:    req.EmotionLabel,
				NoiseScale:      req.NoiseScale,
				NoiseW:          req.NoiseW,
				SentenceSilence: req.SentenceSilence,
			}

			result, err := cs.router.Route(chunkReq)

			chunkResult := &ChunkResult{
				Index: i,
				Total: totalChunks,
				Text:  chunkText,
			}

			if err != nil {
				chunkResult.Error = err
				failedChunks++
				cs.logger.Warn("chunk synthesis failed",
					"chunk", i, "total", totalChunks,
					"error", err.Error(), "request_id", req.RequestID)
			} else {
				chunkResult.Samples = result.Samples
				chunkResult.SampleRate = result.SampleRate
				chunkResult.Duration = result.Duration
				chunkResult.Backend = result.Backend
				completedChunks++
			}

			// Send result
			select {
			case resultCh <- chunkResult:
			case <-ctx.Done():
				return
			}

			// Send progress
			elapsed := time.Since(start)
			estimatedTotal := int64(0)
			if completedChunks > 0 {
				avgPerChunk := elapsed.Milliseconds() / int64(completedChunks)
				estimatedTotal = avgPerChunk * int64(totalChunks)
			}

			progress := &ChunkProgress{
				ChunksTotal:     totalChunks,
				ChunksCompleted: completedChunks,
				ChunksFailed:    failedChunks,
				ProgressPercent: float64(completedChunks+failedChunks) / float64(totalChunks) * 100,
				CurrentChunk:    i,
				ElapsedMS:       elapsed.Milliseconds(),
				EstimatedMS:     estimatedTotal,
			}

			select {
			case progressCh <- progress:
			case <-ctx.Done():
				return
			}
		}

		cs.logger.Info("chunked synthesis complete",
			"completed", completedChunks, "failed", failedChunks,
			"total", totalChunks, "duration_ms", time.Since(start).Milliseconds(),
			"request_id", req.RequestID)
	}()

	return resultCh, progressCh
}

// SynthesizeAll processes all chunks and returns combined results.
// This is the non-streaming version — waits for all chunks to complete.
func (cs *ChunkedSynthesizer) SynthesizeAll(ctx context.Context, req *BackendRequest) (*BackendResult, error) {
	chunks := cs.preprocessor.SplitChunks(req.Text, cs.maxChunkSize)

	if len(chunks) == 0 {
		return &BackendResult{
			Samples:    []float32{},
			SampleRate: 22050,
			Backend:    "none",
		}, nil
	}

	// For single chunk, route directly
	if len(chunks) == 1 {
		return cs.router.Route(req)
	}

	start := time.Now()

	// Process chunks sequentially (order matters for audio concatenation)
	var allSamples []float32
	var sampleRate int
	var backendUsed string
	var mu sync.Mutex

	for i, chunkText := range chunks {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}

		chunkReq := &BackendRequest{
			Text:            chunkText,
			Language:        req.Language,
			VoiceID:         req.VoiceID,
			Speed:           req.Speed,
			SampleRate:      req.SampleRate,
			RequestID:       fmt.Sprintf("%s-chunk%d", req.RequestID, i),
			EmotionLabel:    req.EmotionLabel,
			NoiseScale:      req.NoiseScale,
			NoiseW:          req.NoiseW,
			SentenceSilence: req.SentenceSilence,
		}

		result, err := cs.router.Route(chunkReq)
		if err != nil {
			return nil, fmt.Errorf("chunk %d/%d failed: %w", i+1, len(chunks), err)
		}

		mu.Lock()
		if sampleRate == 0 {
			sampleRate = result.SampleRate
			backendUsed = result.Backend
		}

		allSamples = append(allSamples, result.Samples...)

		// Add inter-sentence silence (configurable)
		silenceDuration := req.SentenceSilence
		if silenceDuration <= 0 {
			silenceDuration = 0.3 // 300ms default
		}
		silenceSamples := int(float64(sampleRate) * silenceDuration)
		silence := make([]float32, silenceSamples)
		allSamples = append(allSamples, silence...)
		mu.Unlock()
	}

	return &BackendResult{
		Samples:    allSamples,
		SampleRate: sampleRate,
		Duration:   time.Since(start),
		Backend:    backendUsed,
		VoiceUsed:  req.VoiceID,
	}, nil
}
