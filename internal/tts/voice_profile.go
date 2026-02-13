// Package tts - voice_profile.go provides custom voice profile management.
// Voice profiles are created from reference audio recordings and can be used
// to modify Piper TTS output to approximate the reference voice characteristics.
package tts

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/tts-engine/tts-engine/internal/logging"
)

// VoiceProfile represents a custom voice created from reference audio.
type VoiceProfile struct {
	ID          string    `json:"id"`
	Name        string    `json:"name"`
	Description string    `json:"description,omitempty"`
	CreatedAt   time.Time `json:"created_at"`
	UpdatedAt   time.Time `json:"updated_at"`

	// Source audio metadata
	SourceFile   string  `json:"source_file"`
	SourceFormat string  `json:"source_format"` // "mp3", "wav"
	DurationSec  float64 `json:"duration_sec"`
	OriginalSNR  float64 `json:"original_snr"`
	CleanedSNR   float64 `json:"cleaned_snr"`
	OriginalSR   int     `json:"original_sample_rate"`
	ProcessedSR  int     `json:"processed_sample_rate"`
	OriginalSize int64   `json:"original_size_bytes"`

	// Extracted voice characteristics
	Characteristics VoiceCharacteristics `json:"characteristics"`

	// Quality metrics
	Quality VoiceQuality `json:"quality"`

	// Training status
	Status      string `json:"status"` // "uploading", "analyzing", "ready", "failed"
	ErrorDetail string `json:"error_detail,omitempty"`

	// Piper tuning parameters derived from voice analysis
	PiperParams VoicePiperParams `json:"piper_params"`
}

// VoiceCharacteristics holds extracted audio features from reference voice.
type VoiceCharacteristics struct {
	// Pitch analysis
	MeanPitchHz float64 `json:"mean_pitch_hz"`
	MinPitchHz  float64 `json:"min_pitch_hz"`
	MaxPitchHz  float64 `json:"max_pitch_hz"`
	PitchStdDev float64 `json:"pitch_std_dev"`
	PitchRange  float64 `json:"pitch_range"`

	// Energy/volume
	MeanEnergy   float64 `json:"mean_energy"`
	EnergyStdDev float64 `json:"energy_std_dev"`
	PeakEnergy   float64 `json:"peak_energy"`

	// Speaking rate
	SpeakingRate  float64 `json:"speaking_rate"`  // syllables/sec estimate
	PauseDuration float64 `json:"pause_duration"` // avg pause between phrases

	// Spectral characteristics (formants approximate vocal tract shape)
	SpectralCentroid float64 `json:"spectral_centroid"`
	SpectralSlope    float64 `json:"spectral_slope"`
	SpectralFlux     float64 `json:"spectral_flux"`
	FormantF1        float64 `json:"formant_f1"` // First formant ~vowel openness
	FormantF2        float64 `json:"formant_f2"` // Second formant ~front/back
	FormantF3        float64 `json:"formant_f3"` // Third formant ~speaker identity

	// Timbre fingerprint (spectral envelope summary, 32 bands)
	SpectralEnvelope []float64 `json:"spectral_envelope"`

	// Voice quality measures
	Jitter           float64 `json:"jitter"`             // Pitch perturbation (%)
	Shimmer          float64 `json:"shimmer"`            // Amplitude perturbation (%)
	HarmonicsToNoise float64 `json:"harmonics_to_noise"` // HNR in dB

	// Gender estimate for model selection
	GenderEstimate string `json:"gender_estimate"` // "male", "female", "neutral"
}

// VoiceQuality holds quality metrics for the voice profile.
type VoiceQuality struct {
	OverallScore     float64  `json:"overall_score"`     // 0-100
	ClarityScore     float64  `json:"clarity_score"`     // 0-100
	ConsistencyScore float64  `json:"consistency_score"` // 0-100
	NoiseLevel       float64  `json:"noise_level"`       // 0-100 (lower = cleaner)
	UsableSeconds    float64  `json:"usable_seconds"`    // Seconds of usable audio
	Warnings         []string `json:"warnings,omitempty"`
}

// VoicePiperParams holds the Piper synthesis parameters tuned for this voice.
type VoicePiperParams struct {
	// Model selection
	PreferredModel string `json:"preferred_model"` // Best matching Piper model

	// Piper parameters tuned to approximate voice
	LengthScale     float64 `json:"length_scale"`     // Speed: tuned from speaking rate
	NoiseScale      float64 `json:"noise_scale"`      // Variation: tuned from pitch variation
	NoiseW          float64 `json:"noise_w"`          // Phoneme width: tuned from spectral characteristics
	SentenceSilence float64 `json:"sentence_silence"` // Pause: tuned from pause duration

	// Post-processing transforms
	PitchShiftSemitones float64 `json:"pitch_shift_semitones"` // Pitch modification
	EnergyScale         float64 `json:"energy_scale"`          // Volume adjustment
	BreathinessMix      float64 `json:"breathiness_mix"`       // Breathiness from HNR
}

// VoiceProfileManager manages custom voice profiles.
type VoiceProfileManager struct {
	profiles  map[string]*VoiceProfile
	mu        sync.RWMutex
	storeDir  string
	uploadDir string
	logger    *logging.Logger
}

// NewVoiceProfileManager creates a new voice profile manager.
func NewVoiceProfileManager(projectRoot string, logger *logging.Logger) (*VoiceProfileManager, error) {
	storeDir := filepath.Join(projectRoot, "data", "voice_profiles")
	uploadDir := filepath.Join(projectRoot, "data", "voice_uploads")

	// Create directories
	for _, dir := range []string{storeDir, uploadDir} {
		if err := os.MkdirAll(dir, 0755); err != nil {
			return nil, fmt.Errorf("create directory %s: %w", dir, err)
		}
	}

	mgr := &VoiceProfileManager{
		profiles:  make(map[string]*VoiceProfile),
		storeDir:  storeDir,
		uploadDir: uploadDir,
		logger:    logger.WithComponent("voice-profiles"),
	}

	// Load existing profiles
	if err := mgr.loadAll(); err != nil {
		logger.Warn("failed to load existing voice profiles", "error", err)
	}

	return mgr, nil
}

// CreateProfile creates a new voice profile from an audio file.
func (m *VoiceProfileManager) CreateProfile(id, name, audioPath string) (*VoiceProfile, error) {
	m.mu.Lock()
	if _, exists := m.profiles[id]; exists {
		m.mu.Unlock()
		return nil, fmt.Errorf("voice profile already exists: %s", id)
	}
	m.mu.Unlock()

	// Detect format
	format := "wav"
	ext := filepath.Ext(audioPath)
	if ext == ".mp3" {
		format = "mp3"
	}

	// Get file info
	fi, err := os.Stat(audioPath)
	if err != nil {
		return nil, fmt.Errorf("audio file not found: %w", err)
	}

	profile := &VoiceProfile{
		ID:           id,
		Name:         name,
		CreatedAt:    time.Now(),
		UpdatedAt:    time.Now(),
		SourceFile:   filepath.Base(audioPath),
		SourceFormat: format,
		OriginalSize: fi.Size(),
		Status:       "uploaded",
	}

	m.mu.Lock()
	m.profiles[id] = profile
	m.mu.Unlock()

	return profile, nil
}

// AnalyzeAndBuild runs the full voice analysis pipeline on a profile.
func (m *VoiceProfileManager) AnalyzeAndBuild(id string, samples []float32, sampleRate int) error {
	m.mu.Lock()
	profile, ok := m.profiles[id]
	if !ok {
		m.mu.Unlock()
		return fmt.Errorf("voice profile not found: %s", id)
	}
	profile.Status = "analyzing"
	m.mu.Unlock()

	m.logger.Info("analyzing voice profile",
		"id", id, "samples", len(samples), "sample_rate", sampleRate)

	// Calculate duration
	duration := float64(len(samples)) / float64(sampleRate)
	if duration < 1.0 {
		profile.Status = "failed"
		profile.ErrorDetail = "audio too short (minimum 1 second)"
		return fmt.Errorf("audio too short: %.1fs", duration)
	}

	profile.DurationSec = duration
	profile.ProcessedSR = sampleRate

	// Step 1: Noise cancellation
	cleanedSamples := noiseCancellation(samples, sampleRate)

	// Step 2: Calculate SNR before/after
	profile.OriginalSNR = calculateSNR(samples, sampleRate)
	profile.CleanedSNR = calculateSNR(cleanedSamples, sampleRate)

	// Step 3: Extract voice characteristics
	chars := analyzeVoiceCharacteristics(cleanedSamples, sampleRate)
	profile.Characteristics = chars

	// Step 4: Calculate quality metrics
	profile.Quality = calculateQuality(cleanedSamples, sampleRate, profile.OriginalSNR, profile.CleanedSNR, duration)

	// Step 5: Derive Piper parameters
	profile.PiperParams = derivePiperParams(chars)

	// Step 6: Update status
	profile.Status = "trained"
	profile.UpdatedAt = time.Now()

	// Step 7: Save to disk
	if err := m.saveProfile(profile); err != nil {
		m.logger.Warn("failed to save voice profile", "id", id, "error", err)
		return err
	}

	m.logger.Info("voice profile ready",
		"id", id, "duration", duration,
		"quality", profile.Quality.OverallScore,
		"snr_before", profile.OriginalSNR,
		"snr_after", profile.CleanedSNR,
		"gender", chars.GenderEstimate,
		"pitch_hz", chars.MeanPitchHz,
		"model", profile.PiperParams.PreferredModel,
	)

	return nil
}

// GetProfile retrieves a voice profile by ID.
func (m *VoiceProfileManager) GetProfile(id string) (*VoiceProfile, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	p, ok := m.profiles[id]
	if !ok {
		return nil, fmt.Errorf("voice profile not found: %s", id)
	}
	return p, nil
}

// ListProfiles returns all voice profiles.
func (m *VoiceProfileManager) ListProfiles() []*VoiceProfile {
	m.mu.RLock()
	defer m.mu.RUnlock()

	result := make([]*VoiceProfile, 0, len(m.profiles))
	for _, p := range m.profiles {
		result = append(result, p)
	}
	return result
}

// DeleteProfile removes a voice profile.
func (m *VoiceProfileManager) DeleteProfile(id string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if _, ok := m.profiles[id]; !ok {
		return fmt.Errorf("voice profile not found: %s", id)
	}

	// Remove file
	path := filepath.Join(m.storeDir, id+".json")
	os.Remove(path)

	delete(m.profiles, id)
	m.logger.Info("voice profile deleted", "id", id)
	return nil
}

// UploadDir returns the upload directory path.
func (m *VoiceProfileManager) UploadDir() string {
	return m.uploadDir
}

// saveProfile writes a profile to disk as JSON.
func (m *VoiceProfileManager) saveProfile(p *VoiceProfile) error {
	data, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal profile: %w", err)
	}

	path := filepath.Join(m.storeDir, p.ID+".json")
	return os.WriteFile(path, data, 0644)
}

// loadAll loads all profiles from disk.
func (m *VoiceProfileManager) loadAll() error {
	entries, err := os.ReadDir(m.storeDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}

	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}

		data, err := os.ReadFile(filepath.Join(m.storeDir, entry.Name()))
		if err != nil {
			m.logger.Warn("failed to read profile", "file", entry.Name(), "error", err)
			continue
		}

		var p VoiceProfile
		if err := json.Unmarshal(data, &p); err != nil {
			m.logger.Warn("failed to parse profile", "file", entry.Name(), "error", err)
			continue
		}

		m.profiles[p.ID] = &p
	}

	m.logger.Info("loaded voice profiles", "count", len(m.profiles))
	return nil
}

// ============ Voice Analysis Functions ============

// noiseCancellation applies spectral subtraction noise reduction.
func noiseCancellation(samples []float32, sampleRate int) []float32 {
	if len(samples) == 0 {
		return samples
	}

	// Frame-based noise estimation and spectral subtraction
	frameSize := sampleRate / 50 // 20ms frames
	if frameSize == 0 {
		frameSize = 320
	}

	// Step 1: Estimate noise floor from the quietest 10% of frames
	type frameInfo struct {
		start  int
		energy float64
	}
	var frames []frameInfo
	for i := 0; i+frameSize <= len(samples); i += frameSize {
		var energy float64
		for j := i; j < i+frameSize; j++ {
			energy += float64(samples[j]) * float64(samples[j])
		}
		energy /= float64(frameSize)
		frames = append(frames, frameInfo{start: i, energy: energy})
	}

	if len(frames) == 0 {
		return samples
	}

	// Sort by energy (insertion sort for small frames)
	for i := 1; i < len(frames); i++ {
		key := frames[i]
		j := i - 1
		for j >= 0 && frames[j].energy > key.energy {
			frames[j+1] = frames[j]
			j--
		}
		frames[j+1] = key
	}

	// Bottom 10% frames are noise
	noiseCutoff := len(frames) / 10
	if noiseCutoff < 1 {
		noiseCutoff = 1
	}

	var noiseFloor float64
	for i := 0; i < noiseCutoff; i++ {
		noiseFloor += frames[i].energy
	}
	noiseFloor /= float64(noiseCutoff)
	noiseThreshold := float32(math.Sqrt(noiseFloor) * 1.5)

	// Step 2: Apply soft noise gate with smooth transitions
	cleaned := make([]float32, len(samples))
	copy(cleaned, samples)

	attackFrames := frameSize / 4  // smooth attack
	releaseFrames := frameSize / 2 // smooth release

	for i := 0; i+frameSize <= len(cleaned); i += frameSize {
		var frameEnergy float64
		for j := i; j < i+frameSize; j++ {
			frameEnergy += float64(cleaned[j]) * float64(cleaned[j])
		}
		frameRMS := float32(math.Sqrt(frameEnergy / float64(frameSize)))

		if frameRMS < noiseThreshold {
			// Soft gate: attenuate rather than zero
			gainFactor := float32(0.0)
			if noiseThreshold > 0 {
				gainFactor = frameRMS / noiseThreshold * 0.3 // keep 30% max in gated regions
			}

			for j := i; j < i+frameSize && j < len(cleaned); j++ {
				// Smooth transition
				posInFrame := j - i
				var envelope float32 = gainFactor
				if posInFrame < attackFrames {
					// Smooth fade-in
					t := float32(posInFrame) / float32(attackFrames)
					prevGain := float32(1.0) // assume previous was ungated
					if i > 0 {
						prevGain = gainFactor
					}
					envelope = prevGain + (gainFactor-prevGain)*t
				} else if posInFrame > frameSize-releaseFrames {
					t := float32(frameSize-posInFrame) / float32(releaseFrames)
					envelope = gainFactor * t
				}
				cleaned[j] *= envelope
			}
		}
	}

	// Step 3: High-pass filter to remove DC offset and low rumble (< 80Hz)
	if sampleRate > 0 {
		// Simple first-order high-pass filter
		rc := 1.0 / (2.0 * math.Pi * 80.0) // 80Hz cutoff
		dt := 1.0 / float64(sampleRate)
		alpha := float32(rc / (rc + dt))

		var prev float32
		for i := 1; i < len(cleaned); i++ {
			cleaned[i] = alpha * (cleaned[i-1] + samples[i] - samples[i-1])
			prev = cleaned[i]
			_ = prev
		}
	}

	return cleaned
}

// analyzeVoiceCharacteristics extracts voice features from cleaned audio.
func analyzeVoiceCharacteristics(samples []float32, sampleRate int) VoiceCharacteristics {
	chars := VoiceCharacteristics{}
	if len(samples) == 0 {
		return chars
	}

	// ---- Pitch Analysis (autocorrelation-based F0 estimation) ----
	pitches := estimatePitchFrames(samples, sampleRate)
	if len(pitches) > 0 {
		var sum, sumSq float64
		chars.MinPitchHz = 9999
		for _, p := range pitches {
			sum += p
			sumSq += p * p
			if p < chars.MinPitchHz {
				chars.MinPitchHz = p
			}
			if p > chars.MaxPitchHz {
				chars.MaxPitchHz = p
			}
		}
		chars.MeanPitchHz = sum / float64(len(pitches))
		chars.PitchStdDev = math.Sqrt(sumSq/float64(len(pitches)) - chars.MeanPitchHz*chars.MeanPitchHz)
		chars.PitchRange = chars.MaxPitchHz - chars.MinPitchHz
	}

	// ---- Gender Estimation from pitch ----
	if chars.MeanPitchHz > 0 {
		if chars.MeanPitchHz < 165 {
			chars.GenderEstimate = "male"
		} else if chars.MeanPitchHz > 200 {
			chars.GenderEstimate = "female"
		} else {
			chars.GenderEstimate = "neutral"
		}
	}

	// ---- Energy Analysis ----
	frameSize := sampleRate / 50 // 20ms
	if frameSize == 0 {
		frameSize = 320
	}
	var energies []float64
	for i := 0; i+frameSize <= len(samples); i += frameSize {
		var e float64
		for j := i; j < i+frameSize; j++ {
			e += float64(samples[j]) * float64(samples[j])
		}
		e = math.Sqrt(e / float64(frameSize))
		energies = append(energies, e)
	}
	if len(energies) > 0 {
		var eSum, eSumSq float64
		for _, e := range energies {
			eSum += e
			eSumSq += e * e
			if e > chars.PeakEnergy {
				chars.PeakEnergy = e
			}
		}
		chars.MeanEnergy = eSum / float64(len(energies))
		chars.EnergyStdDev = math.Sqrt(eSumSq/float64(len(energies)) - chars.MeanEnergy*chars.MeanEnergy)
	}

	// ---- Speaking Rate (estimated from energy contour) ----
	// Count syllable-like energy peaks
	syllableCount := countSyllablePeaks(energies)
	duration := float64(len(samples)) / float64(sampleRate)
	if duration > 0 {
		chars.SpeakingRate = float64(syllableCount) / duration
	}

	// ---- Pause Duration ----
	chars.PauseDuration = estimatePauseDuration(energies, sampleRate, frameSize)

	// ---- Spectral Analysis ----
	chars.SpectralCentroid, chars.SpectralSlope, chars.SpectralFlux = computeSpectralFeatures(samples, sampleRate)

	// ---- Formant Estimation ----
	chars.FormantF1, chars.FormantF2, chars.FormantF3 = estimateFormants(samples, sampleRate)

	// ---- Spectral Envelope (32-band summary) ----
	chars.SpectralEnvelope = computeSpectralEnvelope(samples, sampleRate, 32)

	// ---- Voice Quality: Jitter, Shimmer, HNR ----
	if len(pitches) > 1 {
		chars.Jitter = computeJitter(pitches)
		chars.Shimmer = computeShimmer(energies)
	}
	chars.HarmonicsToNoise = computeHNR(samples, sampleRate)

	return chars
}

// estimatePitchFrames estimates F0 for each voiced frame using autocorrelation.
func estimatePitchFrames(samples []float32, sampleRate int) []float64 {
	frameSize := sampleRate / 20 // 50ms windows
	hopSize := sampleRate / 100  // 10ms hop
	if frameSize == 0 || hopSize == 0 {
		return nil
	}

	minLag := sampleRate / 500 // 500Hz max
	maxLag := sampleRate / 50  // 50Hz min

	var pitches []float64
	for start := 0; start+frameSize <= len(samples); start += hopSize {
		frame := samples[start : start+frameSize]

		// Check if frame is voiced (has enough energy)
		var energy float64
		for _, s := range frame {
			energy += float64(s) * float64(s)
		}
		energy /= float64(frameSize)
		if energy < 1e-6 { // unvoiced/silence
			continue
		}

		// Autocorrelation
		bestLag := 0
		bestCorr := float64(-1)
		for lag := minLag; lag < maxLag && lag < frameSize; lag++ {
			var corr, norm1, norm2 float64
			for j := 0; j < frameSize-lag; j++ {
				corr += float64(frame[j]) * float64(frame[j+lag])
				norm1 += float64(frame[j]) * float64(frame[j])
				norm2 += float64(frame[j+lag]) * float64(frame[j+lag])
			}
			if norm1 > 0 && norm2 > 0 {
				corr /= math.Sqrt(norm1 * norm2)
			}
			if corr > bestCorr {
				bestCorr = corr
				bestLag = lag
			}
		}

		// Only accept if correlation is strong enough (voiced frame)
		if bestCorr > 0.3 && bestLag > 0 {
			pitch := float64(sampleRate) / float64(bestLag)
			if pitch >= 50 && pitch <= 500 { // reasonable vocal range
				pitches = append(pitches, pitch)
			}
		}
	}

	return pitches
}

// countSyllablePeaks counts peaks in energy contour as syllable proxy.
func countSyllablePeaks(energies []float64) int {
	if len(energies) < 3 {
		return 1
	}

	// Mean energy threshold
	var mean float64
	for _, e := range energies {
		mean += e
	}
	mean /= float64(len(energies))
	threshold := mean * 0.5

	peaks := 0
	for i := 1; i < len(energies)-1; i++ {
		if energies[i] > threshold &&
			energies[i] > energies[i-1] &&
			energies[i] > energies[i+1] {
			peaks++
		}
	}

	if peaks == 0 {
		peaks = 1
	}
	return peaks
}

// estimatePauseDuration estimates average pause duration from energy contour.
func estimatePauseDuration(energies []float64, sampleRate, frameSize int) float64 {
	if len(energies) == 0 {
		return 0.3
	}

	var mean float64
	for _, e := range energies {
		mean += e
	}
	mean /= float64(len(energies))
	silenceThreshold := mean * 0.1

	var pauseFrames int
	var pauseCount int
	inPause := false
	for _, e := range energies {
		if e < silenceThreshold {
			if !inPause {
				inPause = true
				pauseCount++
			}
			pauseFrames++
		} else {
			inPause = false
		}
	}

	if pauseCount == 0 {
		return 0.3
	}

	frameDurationSec := float64(frameSize) / float64(sampleRate)
	return float64(pauseFrames) / float64(pauseCount) * frameDurationSec
}

// computeSpectralFeatures computes spectral centroid, slope, and flux.
func computeSpectralFeatures(samples []float32, sampleRate int) (centroid, slope, flux float64) {
	frameSize := 1024
	if frameSize > len(samples) {
		frameSize = len(samples)
	}

	// Simple DFT magnitude for first frame
	magnitudes := make([]float64, frameSize/2)
	for k := 0; k < frameSize/2; k++ {
		var real, imag float64
		freq := float64(k) / float64(frameSize)
		for n := 0; n < frameSize; n++ {
			angle := 2 * math.Pi * freq * float64(n)
			real += float64(samples[n]) * math.Cos(angle)
			imag -= float64(samples[n]) * math.Sin(angle)
		}
		magnitudes[k] = math.Sqrt(real*real + imag*imag)
	}

	// Spectral centroid
	var weightedSum, magSum float64
	for k, mag := range magnitudes {
		freq := float64(k) * float64(sampleRate) / float64(frameSize)
		weightedSum += freq * mag
		magSum += mag
	}
	if magSum > 0 {
		centroid = weightedSum / magSum
	}

	// Spectral slope (linear regression of magnitudes)
	n := float64(len(magnitudes))
	var sumX, sumY, sumXY, sumXX float64
	for i, mag := range magnitudes {
		x := float64(i)
		sumX += x
		sumY += mag
		sumXY += x * mag
		sumXX += x * x
	}
	denom := n*sumXX - sumX*sumX
	if denom != 0 {
		slope = (n*sumXY - sumX*sumY) / denom
	}

	// Spectral flux (if we have enough data for 2 frames)
	if len(samples) >= frameSize*2 {
		magnitudes2 := make([]float64, frameSize/2)
		for k := 0; k < frameSize/2; k++ {
			var real, imag float64
			freq := float64(k) / float64(frameSize)
			for n := 0; n < frameSize; n++ {
				angle := 2 * math.Pi * freq * float64(n)
				real += float64(samples[frameSize+n]) * math.Cos(angle)
				imag -= float64(samples[frameSize+n]) * math.Sin(angle)
			}
			magnitudes2[k] = math.Sqrt(real*real + imag*imag)
		}
		var diffSum float64
		for k := range magnitudes {
			d := magnitudes2[k] - magnitudes[k]
			diffSum += d * d
		}
		flux = math.Sqrt(diffSum / float64(len(magnitudes)))
	}

	return centroid, slope, flux
}

// estimateFormants estimates the first three formant frequencies using LPC-like approach.
func estimateFormants(samples []float32, sampleRate int) (f1, f2, f3 float64) {
	// Use spectral peak picking on a smoothed spectrum
	frameSize := 2048
	if frameSize > len(samples) {
		frameSize = len(samples)
	}

	// Compute magnitude spectrum
	magnitudes := make([]float64, frameSize/2)
	for k := 0; k < frameSize/2; k++ {
		var real, imag float64
		freq := float64(k) / float64(frameSize)
		for n := 0; n < frameSize; n++ {
			angle := 2 * math.Pi * freq * float64(n)
			real += float64(samples[n]) * math.Cos(angle)
			imag -= float64(samples[n]) * math.Sin(angle)
		}
		magnitudes[k] = math.Sqrt(real*real + imag*imag)
	}

	// Smooth the spectrum (moving average)
	smoothed := make([]float64, len(magnitudes))
	windowHalf := 5
	for i := range magnitudes {
		var sum float64
		var cnt int
		for j := i - windowHalf; j <= i+windowHalf; j++ {
			if j >= 0 && j < len(magnitudes) {
				sum += magnitudes[j]
				cnt++
			}
		}
		smoothed[i] = sum / float64(cnt)
	}

	// Find peaks in the spectral envelope (formant candidates)
	var peaks []struct {
		freq float64
		mag  float64
	}
	for i := 2; i < len(smoothed)-2; i++ {
		freq := float64(i) * float64(sampleRate) / float64(frameSize)
		if freq < 100 || freq > 5000 { // formant range
			continue
		}
		if smoothed[i] > smoothed[i-1] && smoothed[i] > smoothed[i+1] &&
			smoothed[i] > smoothed[i-2] && smoothed[i] > smoothed[i+2] {
			peaks = append(peaks, struct {
				freq float64
				mag  float64
			}{freq, smoothed[i]})
		}
	}

	// Assign to formants
	if len(peaks) >= 1 {
		f1 = peaks[0].freq
	} else {
		f1 = 500 // default
	}
	if len(peaks) >= 2 {
		f2 = peaks[1].freq
	} else {
		f2 = 1500
	}
	if len(peaks) >= 3 {
		f3 = peaks[2].freq
	} else {
		f3 = 2500
	}

	return f1, f2, f3
}

// computeSpectralEnvelope computes a band-summarized spectral envelope.
func computeSpectralEnvelope(samples []float32, sampleRate, numBands int) []float64 {
	frameSize := 2048
	if frameSize > len(samples) {
		frameSize = len(samples)
	}

	// Compute magnitude spectrum
	magnitudes := make([]float64, frameSize/2)
	for k := 0; k < frameSize/2; k++ {
		var real, imag float64
		freq := float64(k) / float64(frameSize)
		for n := 0; n < frameSize; n++ {
			angle := 2 * math.Pi * freq * float64(n)
			real += float64(samples[n]) * math.Cos(angle)
			imag -= float64(samples[n]) * math.Sin(angle)
		}
		magnitudes[k] = math.Sqrt(real*real + imag*imag)
	}

	// Average into bands
	envelope := make([]float64, numBands)
	binsPerBand := len(magnitudes) / numBands
	if binsPerBand == 0 {
		binsPerBand = 1
	}

	for b := 0; b < numBands; b++ {
		start := b * binsPerBand
		end := start + binsPerBand
		if end > len(magnitudes) {
			end = len(magnitudes)
		}
		var sum float64
		for i := start; i < end; i++ {
			sum += magnitudes[i]
		}
		if end > start {
			envelope[b] = sum / float64(end-start)
		}
	}

	return envelope
}

// computeJitter calculates pitch perturbation (jitter).
func computeJitter(pitches []float64) float64 {
	if len(pitches) < 2 {
		return 0
	}

	var sumDiff float64
	var mean float64
	for _, p := range pitches {
		mean += p
	}
	mean /= float64(len(pitches))

	for i := 1; i < len(pitches); i++ {
		sumDiff += math.Abs(pitches[i] - pitches[i-1])
	}
	avgDiff := sumDiff / float64(len(pitches)-1)

	if mean > 0 {
		return (avgDiff / mean) * 100 // percentage
	}
	return 0
}

// computeShimmer calculates amplitude perturbation (shimmer).
func computeShimmer(energies []float64) float64 {
	if len(energies) < 2 {
		return 0
	}

	var sumDiff float64
	var mean float64
	for _, e := range energies {
		mean += e
	}
	mean /= float64(len(energies))

	for i := 1; i < len(energies); i++ {
		sumDiff += math.Abs(energies[i] - energies[i-1])
	}
	avgDiff := sumDiff / float64(len(energies)-1)

	if mean > 0 {
		return (avgDiff / mean) * 100
	}
	return 0
}

// computeHNR computes Harmonics-to-Noise Ratio.
func computeHNR(samples []float32, sampleRate int) float64 {
	frameSize := sampleRate / 20 // 50ms
	if frameSize > len(samples) || frameSize == 0 {
		return 20.0 // default
	}

	frame := samples[:frameSize]

	// Autocorrelation at lag 0 (total power)
	var r0 float64
	for _, s := range frame {
		r0 += float64(s) * float64(s)
	}

	if r0 < 1e-10 {
		return 0
	}

	// Find max autocorrelation at plausible pitch periods
	minLag := sampleRate / 500
	maxLag := sampleRate / 50
	var maxR float64
	for lag := minLag; lag < maxLag && lag < frameSize; lag++ {
		var r float64
		for j := 0; j < frameSize-lag; j++ {
			r += float64(frame[j]) * float64(frame[j+lag])
		}
		if r > maxR {
			maxR = r
		}
	}

	// HNR = 10 * log10(harmonic / noise)
	// harmonic ≈ maxR, noise ≈ r0 - maxR
	noise := r0 - maxR
	if noise < 1e-10 {
		return 40.0 // very clean
	}

	return 10 * math.Log10(maxR/noise)
}

// calculateSNR calculates signal-to-noise ratio.
func calculateSNR(samples []float32, sampleRate int) float64 {
	if len(samples) == 0 {
		return 0
	}

	frameSize := sampleRate / 50
	if frameSize == 0 {
		frameSize = 320
	}

	var powers []float64
	for i := 0; i+frameSize <= len(samples); i += frameSize {
		var power float64
		for j := i; j < i+frameSize; j++ {
			power += float64(samples[j]) * float64(samples[j])
		}
		power /= float64(frameSize)
		powers = append(powers, power)
	}

	if len(powers) == 0 {
		return 0
	}

	// Sort ascending
	for i := 1; i < len(powers); i++ {
		key := powers[i]
		j := i - 1
		for j >= 0 && powers[j] > key {
			powers[j+1] = powers[j]
			j--
		}
		powers[j+1] = key
	}

	noiseCutoff := len(powers) * 15 / 100
	if noiseCutoff < 1 {
		noiseCutoff = 1
	}

	var noisePower float64
	for i := 0; i < noiseCutoff; i++ {
		noisePower += powers[i]
	}
	noisePower /= float64(noiseCutoff)

	var signalPower float64
	signalCount := len(powers) - noiseCutoff
	if signalCount == 0 {
		signalCount = 1
	}
	for i := noiseCutoff; i < len(powers); i++ {
		signalPower += powers[i]
	}
	signalPower /= float64(signalCount)

	if noisePower < 1e-10 {
		return 60.0
	}

	return 10 * math.Log10(signalPower/noisePower)
}

// calculateQuality computes voice profile quality metrics.
func calculateQuality(samples []float32, sampleRate int, origSNR, cleanedSNR, duration float64) VoiceQuality {
	q := VoiceQuality{}

	// Clarity: based on SNR
	if cleanedSNR > 40 {
		q.ClarityScore = 95
	} else if cleanedSNR > 30 {
		q.ClarityScore = 85
	} else if cleanedSNR > 20 {
		q.ClarityScore = 70
	} else if cleanedSNR > 10 {
		q.ClarityScore = 50
	} else {
		q.ClarityScore = 30
	}

	// Consistency: based on energy variance
	frameSize := sampleRate / 50
	if frameSize == 0 {
		frameSize = 320
	}
	var energies []float64
	for i := 0; i+frameSize <= len(samples); i += frameSize {
		var e float64
		for j := i; j < i+frameSize; j++ {
			e += float64(samples[j]) * float64(samples[j])
		}
		energies = append(energies, math.Sqrt(e/float64(frameSize)))
	}

	if len(energies) > 0 {
		var mean, variance float64
		for _, e := range energies {
			mean += e
		}
		mean /= float64(len(energies))
		for _, e := range energies {
			d := e - mean
			variance += d * d
		}
		variance /= float64(len(energies))
		cv := math.Sqrt(variance) / (mean + 1e-10) // coefficient of variation

		if cv < 0.5 {
			q.ConsistencyScore = 90
		} else if cv < 1.0 {
			q.ConsistencyScore = 75
		} else if cv < 2.0 {
			q.ConsistencyScore = 55
		} else {
			q.ConsistencyScore = 35
		}
	}

	// Noise level
	if cleanedSNR > 40 {
		q.NoiseLevel = 5
	} else if cleanedSNR > 30 {
		q.NoiseLevel = 15
	} else if cleanedSNR > 20 {
		q.NoiseLevel = 30
	} else {
		q.NoiseLevel = 50
	}

	// Usable seconds
	q.UsableSeconds = duration * (q.ClarityScore / 100.0)

	// Overall score
	q.OverallScore = (q.ClarityScore*0.4 + q.ConsistencyScore*0.3 + (100-q.NoiseLevel)*0.3)

	// Warnings
	if duration < 3.0 {
		q.Warnings = append(q.Warnings, "Very short audio — voice profile may be less accurate")
	}
	if origSNR < 15 {
		q.Warnings = append(q.Warnings, "Source audio has significant noise")
	}
	if origSNR < 10 {
		q.Warnings = append(q.Warnings, "Very noisy source — consider re-recording in quiet environment")
	}

	return q
}

// derivePiperParams determines Piper synthesis parameters to approximate the voice.
func derivePiperParams(chars VoiceCharacteristics) VoicePiperParams {
	params := VoicePiperParams{
		LengthScale:     1.0,
		NoiseScale:      0.667,
		NoiseW:          0.8,
		SentenceSilence: 0.3,
	}

	// Select preferred model based on gender and pitch
	switch chars.GenderEstimate {
	case "male":
		params.PreferredModel = "hi_IN-pratham-medium" // Male voice
	case "female":
		params.PreferredModel = "hi_IN-priyamvada-medium" // Female voice
	default:
		params.PreferredModel = "en_US-lessac-medium" // Neutral
	}

	// Length scale (speed) — derived from speaking rate
	// Normal speaking rate is ~4 syllables/sec
	if chars.SpeakingRate > 0 {
		normalRate := 4.0
		speedRatio := chars.SpeakingRate / normalRate
		if speedRatio > 0.5 && speedRatio < 2.0 {
			params.LengthScale = 1.0 / speedRatio
		}
		// Clamp length scale to reasonable range
		if params.LengthScale < 0.7 {
			params.LengthScale = 0.7
		}
		if params.LengthScale > 1.5 {
			params.LengthScale = 1.5
		}
	}

	// Noise scale — derived from pitch variation (more variation = more expressive)
	if chars.PitchStdDev > 0 {
		normalStdDev := 30.0 // typical std dev in Hz
		expressiveness := chars.PitchStdDev / normalStdDev
		params.NoiseScale = 0.5 + 0.3*math.Min(expressiveness, 1.0)
		// Clamp to safe range
		if params.NoiseScale < 0.3 {
			params.NoiseScale = 0.3
		}
		if params.NoiseScale > 0.9 {
			params.NoiseScale = 0.9
		}
	}

	// Noise W — derived from spectral characteristics
	if chars.SpectralFlux > 0 {
		params.NoiseW = 0.6 + 0.2*math.Min(chars.SpectralFlux/10.0, 1.0)
	}

	// Sentence silence — from pause duration
	if chars.PauseDuration > 0.1 && chars.PauseDuration < 1.0 {
		params.SentenceSilence = chars.PauseDuration
	}

	// Pitch shift — difference from Piper model's typical pitch
	// Male models ~120Hz, Female models ~220Hz
	// Clamp to ±4 semitones to avoid destroying audio quality
	modelPitch := 120.0
	if chars.GenderEstimate == "female" {
		modelPitch = 220.0
	}
	if chars.MeanPitchHz > 0 {
		pitchRatio := chars.MeanPitchHz / modelPitch
		if pitchRatio != 1.0 {
			params.PitchShiftSemitones = 12 * math.Log2(pitchRatio)
		}
		// Clamp pitch shift to ±4 semitones for quality preservation
		if params.PitchShiftSemitones > 4.0 {
			params.PitchShiftSemitones = 4.0
		}
		if params.PitchShiftSemitones < -4.0 {
			params.PitchShiftSemitones = -4.0
		}
	}

	// Energy scale — keep close to 1.0 to preserve natural volume
	if chars.MeanEnergy > 0 {
		// Target ~0.1 RMS but clamp tightly around 1.0
		params.EnergyScale = 0.1 / chars.MeanEnergy
		if params.EnergyScale > 1.5 {
			params.EnergyScale = 1.5
		}
		if params.EnergyScale < 0.7 {
			params.EnergyScale = 0.7
		}
	} else {
		params.EnergyScale = 1.0
	}

	// Breathiness from HNR
	if chars.HarmonicsToNoise < 15 {
		params.BreathinessMix = 0.15 // slightly breathy
	} else if chars.HarmonicsToNoise < 25 {
		params.BreathinessMix = 0.08
	} else {
		params.BreathinessMix = 0.03 // clear voice
	}

	return params
}
