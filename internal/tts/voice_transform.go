// Package tts - voice_transform.go provides voice transformation post-processing.
// After Piper generates base TTS audio, these transforms modify the output
// to approximate the custom voice profile's characteristics.
package tts

import (
	"math"
)

// ApplyVoiceTransform modifies Piper output audio to match a custom voice profile.
// Uses conservative transforms to preserve speech quality while approximating voice characteristics.
func ApplyVoiceTransform(samples []float32, sampleRate int, profile *VoiceProfile) []float32 {
	if profile == nil || profile.Status != "trained" {
		return samples
	}

	params := profile.PiperParams
	result := make([]float32, len(samples))
	copy(result, samples)

	// Step 1: Gentle pitch shift (clamp to ±4 semitones for quality)
	pitchShift := params.PitchShiftSemitones
	if pitchShift > 4.0 {
		pitchShift = 4.0
	}
	if pitchShift < -4.0 {
		pitchShift = -4.0
	}
	if math.Abs(pitchShift) > 0.5 { // Only shift if meaningful
		result = pitchShiftAudio(result, sampleRate, pitchShift)
	}

	// Step 2: Energy/volume adjustment (keep close to 1.0)
	energyScale := params.EnergyScale
	if energyScale < 0.7 {
		energyScale = 0.7
	}
	if energyScale > 1.5 {
		energyScale = 1.5
	}
	if energyScale != 0 && math.Abs(energyScale-1.0) > 0.05 {
		for i := range result {
			result[i] *= float32(energyScale)
		}
	}

	// Step 3: Slight breathiness (very conservative)
	breathiness := params.BreathinessMix
	if breathiness > 0.2 {
		breathiness = 0.2 // cap breathiness
	}
	if breathiness > 0.05 {
		result = addBreathiness(result, sampleRate, breathiness)
	}

	// Step 4: Spectral envelope matching (gentle, 10% blend)
	if len(profile.Characteristics.SpectralEnvelope) > 0 {
		result = applySpectralShaping(result, sampleRate, profile.Characteristics.SpectralEnvelope)
	}

	// Step 5: Normalize to prevent clipping
	normalizeInPlace(result)

	return result
}

// pitchShiftAudio shifts pitch by the given number of semitones using PSOLA-like approach.
func pitchShiftAudio(samples []float32, sampleRate int, semitones float64) []float32 {
	if len(samples) == 0 || semitones == 0 {
		return samples
	}

	// Clamp to reasonable range
	if semitones > 12 {
		semitones = 12
	}
	if semitones < -12 {
		semitones = -12
	}

	// Pitch ratio
	ratio := math.Pow(2, semitones/12.0)

	// Simple resampling-based pitch shift (changes both pitch and speed)
	// Then time-stretch to restore original duration
	newLen := int(float64(len(samples)) / ratio)
	if newLen == 0 {
		return samples
	}

	// Phase 1: Resample to change pitch
	resampled := make([]float32, newLen)
	for i := 0; i < newLen; i++ {
		srcPos := float64(i) * ratio
		srcIdx := int(srcPos)
		frac := float32(srcPos - float64(srcIdx))

		if srcIdx+1 < len(samples) {
			resampled[i] = samples[srcIdx]*(1-frac) + samples[srcIdx+1]*frac
		} else if srcIdx < len(samples) {
			resampled[i] = samples[srcIdx]
		}
	}

	// Phase 2: Time-stretch back to original length using overlap-add
	result := timeStretch(resampled, float64(len(samples))/float64(newLen), sampleRate)

	return result
}

// timeStretch changes the duration without affecting pitch using OLA (overlap-add).
func timeStretch(samples []float32, factor float64, sampleRate int) []float32 {
	if factor == 1.0 || len(samples) == 0 {
		return samples
	}

	windowSize := sampleRate / 20 // 50ms window
	if windowSize > len(samples) {
		windowSize = len(samples)
	}
	if windowSize < 64 {
		windowSize = 64
	}

	hopAnalysis := windowSize / 4
	hopSynthesis := int(float64(hopAnalysis) * factor)

	outputLen := int(float64(len(samples)) * factor)
	output := make([]float32, outputLen)
	windowFunc := make([]float32, windowSize)

	// Hann window
	for i := range windowFunc {
		windowFunc[i] = float32(0.5 * (1 - math.Cos(2*math.Pi*float64(i)/float64(windowSize-1))))
	}

	// Normalization buffer to handle overlapping windows
	normBuf := make([]float32, outputLen)

	analysisPos := 0
	synthPos := 0

	for analysisPos+windowSize <= len(samples) && synthPos+windowSize <= outputLen {
		// Apply window and add to output
		for i := 0; i < windowSize; i++ {
			outIdx := synthPos + i
			if outIdx < outputLen {
				output[outIdx] += samples[analysisPos+i] * windowFunc[i]
				normBuf[outIdx] += windowFunc[i] * windowFunc[i]
			}
		}

		analysisPos += hopAnalysis
		synthPos += hopSynthesis
	}

	// Normalize
	for i := range output {
		if normBuf[i] > 1e-6 {
			output[i] /= normBuf[i]
		}
	}

	return output
}

// addBreathiness mixes filtered noise to simulate breathy voice quality.
func addBreathiness(samples []float32, sampleRate int, mix float64) []float32 {
	if mix <= 0 || len(samples) == 0 {
		return samples
	}

	result := make([]float32, len(samples))

	// Generate band-limited noise (500-4000Hz) using filtered white noise
	// Simple LCG for deterministic noise
	seed := uint32(42)

	// Compute RMS of input for scaling
	var rms float64
	for _, s := range samples {
		rms += float64(s) * float64(s)
	}
	rms = math.Sqrt(rms / float64(len(samples)))

	// Low-pass and high-pass filtered noise
	var prevNoise, lpPrev float32
	for i, s := range samples {
		// Generate noise
		seed = seed*1103515245 + 12345
		noise := float32(int32(seed)>>16) / 32768.0

		// High-pass filter at ~500Hz
		rc := 1.0 / (2.0 * math.Pi * 500.0)
		dt := 1.0 / float64(sampleRate)
		alpha := float32(rc / (rc + dt))
		hpNoise := alpha * (prevNoise + noise - lpPrev)
		prevNoise = hpNoise
		lpPrev = noise

		// Low-pass at ~4000Hz
		rc2 := 1.0 / (2.0 * math.Pi * 4000.0)
		alpha2 := float32(dt / (rc2 + dt))
		if i > 0 {
			hpNoise = result[i-1]*float32(mix)*alpha2 + hpNoise*(1-alpha2)
		}

		// Scale noise to match signal RMS
		scaledNoise := hpNoise * float32(rms) * float32(mix)

		// Envelope-follow the original signal
		envelope := float32(math.Abs(float64(s)))
		result[i] = s*(1-float32(mix)*0.5) + scaledNoise*envelope
	}

	return result
}

// applySpectralShaping applies a target spectral envelope to approximate formant matching.
func applySpectralShaping(samples []float32, sampleRate int, targetEnvelope []float64) []float32 {
	if len(targetEnvelope) == 0 || len(samples) < 256 {
		return samples
	}

	// Simple approach: apply per-frame spectral weighting
	// This is a lightweight approximation of full spectral envelope matching
	frameSize := 512
	hopSize := frameSize / 2
	result := make([]float32, len(samples))
	copy(result, samples)

	numBands := len(targetEnvelope)
	binsPerBand := (frameSize / 2) / numBands
	if binsPerBand == 0 {
		binsPerBand = 1
	}

	// Compute target envelope norm
	var targetMax float64
	for _, v := range targetEnvelope {
		if v > targetMax {
			targetMax = v
		}
	}
	if targetMax == 0 {
		return samples
	}

	for start := 0; start+frameSize <= len(samples); start += hopSize {
		// Compute current frame's spectral envelope
		currentEnvelope := make([]float64, numBands)
		for b := 0; b < numBands; b++ {
			binStart := b * binsPerBand
			binEnd := binStart + binsPerBand
			if binEnd > frameSize/2 {
				binEnd = frameSize / 2
			}

			var bandEnergy float64
			for k := binStart; k < binEnd; k++ {
				var real, imag float64
				freq := float64(k) / float64(frameSize)
				for n := 0; n < frameSize; n++ {
					idx := start + n
					if idx >= len(samples) {
						break
					}
					angle := 2 * math.Pi * freq * float64(n)
					real += float64(samples[idx]) * math.Cos(angle)
					imag -= float64(samples[idx]) * math.Sin(angle)
				}
				bandEnergy += math.Sqrt(real*real + imag*imag)
			}
			currentEnvelope[b] = bandEnergy / float64(binsPerBand)
		}

		// Compute gain per band (gentle shaping, don't distort too much)
		var currentMax float64
		for _, v := range currentEnvelope {
			if v > currentMax {
				currentMax = v
			}
		}

		if currentMax < 1e-10 {
			continue
		}

		// Mild spectral shaping (blend 10% toward target — very conservative)
		blendFactor := 0.1
		for b := 0; b < numBands; b++ {
			targetNorm := targetEnvelope[b] / targetMax
			currentNorm := currentEnvelope[b] / currentMax

			if currentNorm < 1e-10 {
				continue
			}

			gain := 1.0 + blendFactor*(targetNorm/currentNorm-1.0)
			if gain > 1.5 {
				gain = 1.5
			}
			if gain < 0.6 {
				gain = 0.6
			}

			// Apply gain to samples in this band's frequency range
			// Simplified: apply time-domain gain modulation
			bandStart := start + (b*hopSize)/numBands
			bandEnd := start + ((b+1)*hopSize)/numBands
			if bandEnd > len(result) {
				bandEnd = len(result)
			}
			for i := bandStart; i < bandEnd; i++ {
				result[i] *= float32(gain)
			}
		}
	}

	return result
}

// normalizeInPlace normalizes audio to prevent clipping.
func normalizeInPlace(samples []float32) {
	if len(samples) == 0 {
		return
	}

	var maxAbs float32
	for _, s := range samples {
		abs := float32(math.Abs(float64(s)))
		if abs > maxAbs {
			maxAbs = abs
		}
	}

	if maxAbs > 1.0 {
		scale := 0.95 / maxAbs
		for i := range samples {
			samples[i] *= scale
		}
	}
}

// computeVoiceSimilarity computes a similarity score between synthesized audio
// and the reference voice profile (0-100%).
func computeVoiceSimilarity(synthesized []float32, sampleRate int, profile *VoiceProfile) float64 {
	if len(synthesized) == 0 || profile == nil {
		return 0
	}

	// Analyze the synthesized audio
	synthChars := analyzeVoiceCharacteristics(synthesized, sampleRate)
	refChars := profile.Characteristics

	var totalScore float64
	var weights float64

	// Pitch similarity (most important for voice identity)
	if refChars.MeanPitchHz > 0 && synthChars.MeanPitchHz > 0 {
		pitchRatio := synthChars.MeanPitchHz / refChars.MeanPitchHz
		pitchSim := 1.0 - math.Abs(1.0-pitchRatio)
		if pitchSim < 0 {
			pitchSim = 0
		}
		totalScore += pitchSim * 30 // 30% weight
		weights += 30
	}

	// Energy similarity
	if refChars.MeanEnergy > 0 && synthChars.MeanEnergy > 0 {
		energyRatio := synthChars.MeanEnergy / refChars.MeanEnergy
		energySim := 1.0 - math.Abs(1.0-energyRatio)
		if energySim < 0 {
			energySim = 0
		}
		totalScore += energySim * 15
		weights += 15
	}

	// Speaking rate similarity
	if refChars.SpeakingRate > 0 && synthChars.SpeakingRate > 0 {
		rateSim := 1.0 - math.Abs(refChars.SpeakingRate-synthChars.SpeakingRate)/refChars.SpeakingRate
		if rateSim < 0 {
			rateSim = 0
		}
		totalScore += rateSim * 15
		weights += 15
	}

	// Spectral centroid similarity
	if refChars.SpectralCentroid > 0 && synthChars.SpectralCentroid > 0 {
		centroidRatio := synthChars.SpectralCentroid / refChars.SpectralCentroid
		centroidSim := 1.0 - math.Abs(1.0-centroidRatio)
		if centroidSim < 0 {
			centroidSim = 0
		}
		totalScore += centroidSim * 20
		weights += 20
	}

	// Spectral envelope similarity (cosine similarity)
	if len(refChars.SpectralEnvelope) > 0 && len(synthChars.SpectralEnvelope) > 0 {
		minLen := len(refChars.SpectralEnvelope)
		if len(synthChars.SpectralEnvelope) < minLen {
			minLen = len(synthChars.SpectralEnvelope)
		}

		var dotProd, normA, normB float64
		for i := 0; i < minLen; i++ {
			dotProd += refChars.SpectralEnvelope[i] * synthChars.SpectralEnvelope[i]
			normA += refChars.SpectralEnvelope[i] * refChars.SpectralEnvelope[i]
			normB += synthChars.SpectralEnvelope[i] * synthChars.SpectralEnvelope[i]
		}
		if normA > 0 && normB > 0 {
			cosineSim := dotProd / (math.Sqrt(normA) * math.Sqrt(normB))
			totalScore += cosineSim * 20
			weights += 20
		}
	}

	if weights == 0 {
		return 50 // default
	}

	score := (totalScore / weights) * 100
	if score > 100 {
		score = 100
	}
	if score < 0 {
		score = 0
	}

	return score
}
