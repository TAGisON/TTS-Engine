// Package embeddings provides voice embedding management:
// ingestion, preprocessing, storage, and retrieval.
package embeddings

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/tts-engine/tts-engine/internal/audio"
	"github.com/tts-engine/tts-engine/internal/config"
	"github.com/tts-engine/tts-engine/internal/logging"
)

// ConsentText is the sample consent language for voice ingestion.
const ConsentText = `VOICE DATA CONSENT

By providing your voice recording, you consent to the following:

1. Your voice recording will be processed to create a mathematical representation
   (voice embedding) of your vocal characteristics.
2. The original audio recording will be deleted after embedding extraction.
3. The voice embedding will be stored securely and encrypted at rest.
4. The embedding will be used solely for text-to-speech synthesis to generate
   speech that resembles your voice.
5. You may request deletion of your voice embedding at any time by contacting
   the system administrator or using the 'voicectl delete' command.
6. Your voice data will not be shared with third parties without your explicit
   additional consent.
7. The embedding cannot be reverse-engineered to reconstruct your original
   voice recording.

By proceeding with --consent-given, you acknowledge and agree to these terms.`

// VoiceEmbedding represents a stored voice embedding.
type VoiceEmbedding struct {
	ID               string    `json:"id"`
	Embedding        []float32 `json:"embedding"`
	EmbeddingDim     int       `json:"embedding_dim"`
	AudioDurationSec float64   `json:"audio_duration_sec"`
	SNR              float64   `json:"snr"`
	SampleRate       int       `json:"sample_rate"`
	CreatedAt        time.Time `json:"created_at"`
	ConsentGiven     bool      `json:"consent_given"`
	ConsentTimestamp time.Time `json:"consent_timestamp"`
}

// IngestResult contains the results of voice ingestion.
type IngestResult struct {
	Embedding        []float32
	AudioDurationSec float64
	SNR              float64
	SampleRate       int
}

// Pipeline handles voice audio ingestion and embedding extraction.
type Pipeline struct {
	cfg    config.EmbeddingsConfig
	logger *logging.Logger
}

// NewPipeline creates a new voice ingestion pipeline.
func NewPipeline(cfg config.EmbeddingsConfig, logger *logging.Logger) *Pipeline {
	return &Pipeline{
		cfg:    cfg,
		logger: logger.WithComponent("embedding-pipeline"),
	}
}

// Ingest processes a voice audio file and extracts a speaker embedding.
func (p *Pipeline) Ingest(voiceID, audioFile string) (*IngestResult, error) {
	p.logger.Info("starting voice ingestion",
		"voice_id", voiceID,
		"audio_file", audioFile,
	)

	// Step 1: Load and validate audio
	samples, sampleRate, err := loadAudio(audioFile)
	if err != nil {
		return nil, fmt.Errorf("load audio: %w", err)
	}

	duration := float64(len(samples)) / float64(sampleRate)
	p.logger.Info("audio loaded",
		"duration_sec", duration,
		"sample_rate", sampleRate,
		"samples", len(samples),
	)

	// Validate duration
	if duration < p.cfg.MinAudioDuration {
		return nil, fmt.Errorf("audio too short: %.1fs (minimum: %.1fs)", duration, p.cfg.MinAudioDuration)
	}
	if duration > p.cfg.MaxAudioDuration {
		return nil, fmt.Errorf("audio too long: %.1fs (maximum: %.1fs)", duration, p.cfg.MaxAudioDuration)
	}

	// Step 2: Resample to required sample rate
	if sampleRate != p.cfg.RequiredSR {
		resampler := audio.NewResampler(sampleRate, p.cfg.RequiredSR, audio.QualityVeryHigh)
		samples = resampler.Process(samples)
		sampleRate = p.cfg.RequiredSR
		resampler.Close()
	}

	// Step 3: Pre-processing
	// VAD (Voice Activity Detection) - trim silence
	samples = trimSilence(samples, sampleRate)

	// Loudness normalization
	audio.NormalizeLoudness(samples, 0.1)

	// Step 4: Calculate SNR
	snr := audio.CalculateSNR(samples, sampleRate)
	if snr < p.cfg.MinSNR {
		return nil, fmt.Errorf("audio SNR too low: %.1f dB (minimum: %.1f dB)", snr, p.cfg.MinSNR)
	}
	p.logger.Info("audio quality check passed", "snr", snr)

	// Step 5: Extract embedding
	// In production: ECAPA-TDNN ONNX model inference
	// For skeleton: generate deterministic pseudo-embedding
	embedding := extractEmbedding(samples, sampleRate, p.cfg.EmbeddingDim)

	return &IngestResult{
		Embedding:        embedding,
		AudioDurationSec: duration,
		SNR:              snr,
		SampleRate:       sampleRate,
	}, nil
}

// Store manages voice embedding storage with encryption at rest.
type Store struct {
	cfg       config.EmbeddingsConfig
	logger    *logging.Logger
	mu        sync.RWMutex
	cache     map[string]*VoiceEmbedding
	cryptoKey []byte
}

// NewStore creates a new embedding store.
func NewStore(cfg config.EmbeddingsConfig, logger *logging.Logger) (*Store, error) {
	s := &Store{
		cfg:    cfg,
		logger: logger.WithComponent("embedding-store"),
		cache:  make(map[string]*VoiceEmbedding),
	}

	// Create store directory
	if err := os.MkdirAll(cfg.StorePath, 0700); err != nil {
		return nil, fmt.Errorf("create store dir: %w", err)
	}

	// Load encryption key
	if cfg.EncryptionKey != "" {
		key, err := os.ReadFile(cfg.EncryptionKey)
		if err != nil {
			logger.Warn("encryption key not found, embeddings will be stored unencrypted")
		} else {
			s.cryptoKey = key[:32] // AES-256
		}
	}

	// Load existing embeddings into cache
	if err := s.loadAll(); err != nil {
		logger.Warn("failed to load existing embeddings", "error", err)
	}

	return s, nil
}

// Save stores a voice embedding.
func (s *Store) Save(voiceID string, result *IngestResult) error {
	ve := &VoiceEmbedding{
		ID:               voiceID,
		Embedding:        result.Embedding,
		EmbeddingDim:     len(result.Embedding),
		AudioDurationSec: result.AudioDurationSec,
		SNR:              result.SNR,
		SampleRate:       result.SampleRate,
		CreatedAt:        time.Now(),
		ConsentGiven:     true,
		ConsentTimestamp: time.Now(),
	}

	// Serialize
	data, err := json.Marshal(ve)
	if err != nil {
		return fmt.Errorf("marshal embedding: %w", err)
	}

	// Encrypt if key available
	if s.cryptoKey != nil {
		data, err = encrypt(data, s.cryptoKey)
		if err != nil {
			return fmt.Errorf("encrypt embedding: %w", err)
		}
	}

	// Write to disk
	path := filepath.Join(s.cfg.StorePath, voiceID+".emb")
	if err := os.WriteFile(path, data, 0600); err != nil {
		return fmt.Errorf("write embedding: %w", err)
	}

	// Update cache
	s.mu.Lock()
	s.cache[voiceID] = ve
	s.mu.Unlock()

	s.logger.Info("embedding saved", "voice_id", voiceID)
	return nil
}

// Get retrieves a voice embedding by ID.
func (s *Store) Get(voiceID string) (*VoiceEmbedding, error) {
	s.mu.RLock()
	ve, ok := s.cache[voiceID]
	s.mu.RUnlock()

	if ok {
		return ve, nil
	}

	return nil, fmt.Errorf("voice not found: %s", voiceID)
}

// List returns all stored voice embeddings (without embedding data).
func (s *Store) List() ([]*VoiceEmbedding, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	var result []*VoiceEmbedding
	for _, ve := range s.cache {
		result = append(result, ve)
	}
	return result, nil
}

// Delete removes a voice embedding and purges all associated data.
func (s *Store) Delete(voiceID string) error {
	// Remove from disk
	path := filepath.Join(s.cfg.StorePath, voiceID+".emb")
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("delete embedding file: %w", err)
	}

	// Remove from cache
	s.mu.Lock()
	delete(s.cache, voiceID)
	s.mu.Unlock()

	s.logger.Info("embedding deleted", "voice_id", voiceID)
	return nil
}

func (s *Store) loadAll() error {
	entries, err := os.ReadDir(s.cfg.StorePath)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}

	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".emb" {
			continue
		}

		data, err := os.ReadFile(filepath.Join(s.cfg.StorePath, entry.Name()))
		if err != nil {
			s.logger.Warn("failed to read embedding", "file", entry.Name(), "error", err)
			continue
		}

		// Decrypt if needed
		if s.cryptoKey != nil {
			data, err = decrypt(data, s.cryptoKey)
			if err != nil {
				s.logger.Warn("failed to decrypt embedding", "file", entry.Name(), "error", err)
				continue
			}
		}

		var ve VoiceEmbedding
		if err := json.Unmarshal(data, &ve); err != nil {
			s.logger.Warn("failed to parse embedding", "file", entry.Name(), "error", err)
			continue
		}

		s.cache[ve.ID] = &ve
	}

	s.logger.Info("loaded embeddings", "count", len(s.cache))
	return nil
}

// loadAudio loads a WAV file and returns float32 samples.
func loadAudio(path string) ([]float32, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()

	// Read WAV header
	header := make([]byte, 44)
	if _, err := io.ReadFull(f, header); err != nil {
		return nil, 0, fmt.Errorf("read wav header: %w", err)
	}

	// Parse header
	if string(header[0:4]) != "RIFF" || string(header[8:12]) != "WAVE" {
		return nil, 0, fmt.Errorf("not a WAV file")
	}

	numChannels := int(header[22]) | int(header[23])<<8
	sampleRate := int(header[24]) | int(header[25])<<8 | int(header[26])<<16 | int(header[27])<<24
	bitsPerSample := int(header[34]) | int(header[35])<<8
	dataSize := int(header[40]) | int(header[41])<<8 | int(header[42])<<16 | int(header[43])<<24

	if bitsPerSample != 16 {
		return nil, 0, fmt.Errorf("only 16-bit WAV supported, got %d-bit", bitsPerSample)
	}

	// Read samples
	rawData := make([]byte, dataSize)
	n, err := io.ReadFull(f, rawData)
	if err != nil && err != io.ErrUnexpectedEOF {
		return nil, 0, fmt.Errorf("read wav data: %w", err)
	}
	rawData = rawData[:n]

	numSamples := n / (numChannels * 2)
	samples := make([]float32, numSamples)

	for i := 0; i < numSamples; i++ {
		offset := i * numChannels * 2
		if offset+1 >= len(rawData) {
			break
		}
		s := int16(rawData[offset]) | int16(rawData[offset+1])<<8
		samples[i] = float32(s) / 32768.0
	}

	return samples, sampleRate, nil
}

// trimSilence removes leading and trailing silence using energy-based VAD.
func trimSilence(samples []float32, sampleRate int) []float32 {
	frameSize := sampleRate / 100 // 10ms frames
	if frameSize == 0 {
		return samples
	}

	threshold := float32(0.01) // -40dB

	// Find first non-silent frame
	start := 0
	for i := 0; i+frameSize <= len(samples); i += frameSize {
		var energy float32
		for j := i; j < i+frameSize; j++ {
			energy += samples[j] * samples[j]
		}
		energy /= float32(frameSize)
		if energy > threshold {
			start = i
			break
		}
	}

	// Find last non-silent frame
	end := len(samples)
	for i := len(samples) - frameSize; i >= 0; i -= frameSize {
		var energy float32
		for j := i; j < i+frameSize && j < len(samples); j++ {
			energy += samples[j] * samples[j]
		}
		energy /= float32(frameSize)
		if energy > threshold {
			end = i + frameSize
			break
		}
	}

	if start >= end {
		return samples
	}

	return samples[start:end]
}

// extractEmbedding extracts a speaker embedding using ECAPA-TDNN.
// In production: runs ONNX model. For skeleton: generates deterministic pseudo-embedding.
func extractEmbedding(samples []float32, sampleRate, dim int) []float32 {
	// In production:
	// 1. Extract mel-spectrogram features
	// 2. Run ECAPA-TDNN ONNX model
	// 3. L2-normalize embedding
	//
	// For skeleton: generate a deterministic pseudo-embedding from audio statistics
	embedding := make([]float32, dim)

	// Use audio statistics to create a "fingerprint"
	chunkSize := len(samples) / dim
	if chunkSize == 0 {
		chunkSize = 1
	}

	for i := 0; i < dim; i++ {
		start := i * chunkSize
		end := start + chunkSize
		if end > len(samples) {
			end = len(samples)
		}

		var sum float32
		for j := start; j < end; j++ {
			sum += samples[j]
		}
		embedding[i] = sum / float32(end-start)
	}

	// L2 normalize
	var norm float32
	for _, v := range embedding {
		norm += v * v
	}
	if norm > 0 {
		norm = float32(1.0 / float64(norm))
		for i := range embedding {
			embedding[i] *= norm
		}
	}

	return embedding
}

// encrypt encrypts data using AES-256-GCM.
func encrypt(plaintext, key []byte) ([]byte, error) {
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}

	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, err
	}

	nonce := make([]byte, gcm.NonceSize())
	if _, err := io.ReadFull(rand.Reader, nonce); err != nil {
		return nil, err
	}

	return gcm.Seal(nonce, nonce, plaintext, nil), nil
}

// decrypt decrypts data using AES-256-GCM.
func decrypt(ciphertext, key []byte) ([]byte, error) {
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}

	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, err
	}

	nonceSize := gcm.NonceSize()
	if len(ciphertext) < nonceSize {
		return nil, fmt.Errorf("ciphertext too short")
	}

	nonce, ciphertext := ciphertext[:nonceSize], ciphertext[nonceSize:]
	return gcm.Open(nil, nonce, ciphertext, nil)
}
