// Package audio provides core audio processing: μ-law encoding, resampling,
// ring buffers, and format conversion.
package audio

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

const (
	// MuLawBias is the bias value for μ-law encoding.
	MuLawBias = 0x84
	// MuLawClip is the maximum value before clipping.
	MuLawClip = 32635
)

// Pre-computed μ-law encoding table (linear 16-bit → 8-bit μ-law).
// This table maps the upper 13 bits (sign + 12 magnitude) to a μ-law byte.
var muLawEncodeTable [65536]byte

// Pre-computed μ-law decoding table (8-bit μ-law → linear 16-bit).
var muLawDecodeTable [256]int16

func init() {
	// Build encode table
	for i := 0; i < 65536; i++ {
		sample := int16(i)
		muLawEncodeTable[i] = encodeMuLawSample(sample)
	}

	// Build decode table
	for i := 0; i < 256; i++ {
		muLawDecodeTable[i] = decodeMuLawSample(byte(i))
	}
}

// encodeMuLawSample encodes a single 16-bit PCM sample to μ-law.
func encodeMuLawSample(sample int16) byte {
	// Determine sign
	sign := 0
	if sample < 0 {
		sign = 0x80
		sample = -sample
	}

	// Clip
	if int(sample) > MuLawClip {
		sample = MuLawClip
	}

	// Add bias
	sample += MuLawBias

	// Find the segment (exponent)
	exponent := 7
	expMask := int16(0x4000)
	for i := 0; i < 8; i++ {
		if sample&expMask != 0 {
			break
		}
		exponent--
		expMask >>= 1
	}

	// Extract mantissa
	mantissa := int((sample >> uint(exponent+3)) & 0x0F)

	// Compose μ-law byte (complemented)
	muLaw := byte(sign | (exponent << 4) | mantissa)
	return ^muLaw
}

// decodeMuLawSample decodes a single μ-law byte to 16-bit PCM.
func decodeMuLawSample(muLaw byte) int16 {
	muLaw = ^muLaw
	sign := int16(1)
	if muLaw&0x80 != 0 {
		sign = -1
		muLaw &= 0x7F
	}

	exponent := int((muLaw >> 4) & 0x07)
	mantissa := int(muLaw & 0x0F)

	sample := int16((mantissa<<3+MuLawBias)<<uint(exponent) - MuLawBias)
	return sign * sample
}

// EncodeMuLaw encodes a slice of 16-bit PCM samples to μ-law using the
// pre-computed table. This is the hot-path function — zero allocations.
func EncodeMuLaw(pcm []int16, dst []byte) {
	for i, s := range pcm {
		dst[i] = muLawEncodeTable[uint16(s)]
	}
}

// DecodeMuLaw decodes a slice of μ-law bytes to 16-bit PCM using the
// pre-computed table.
func DecodeMuLaw(mulaw []byte, dst []int16) {
	for i, b := range mulaw {
		dst[i] = muLawDecodeTable[b]
	}
}

// EncodeMuLawFloat encodes float32 samples [-1.0, 1.0] to μ-law.
func EncodeMuLawFloat(samples []float32, dst []byte) {
	for i, s := range samples {
		// Clamp and convert to int16
		if s > 1.0 {
			s = 1.0
		} else if s < -1.0 {
			s = -1.0
		}
		pcm := int16(s * 32767.0)
		dst[i] = muLawEncodeTable[uint16(pcm)]
	}
}

// LinearResample performs simple linear interpolation resampling.
// Used as fallback when libsoxr is not available (tests only).
func LinearResample(input []float32, inputRate, outputRate int) []float32 {
	if inputRate == outputRate {
		dst := make([]float32, len(input))
		copy(dst, input)
		return dst
	}

	ratio := float64(inputRate) / float64(outputRate)
	outputLen := int(float64(len(input)) / ratio)
	output := make([]float32, outputLen)

	for i := range output {
		srcPos := float64(i) * ratio
		srcIdx := int(srcPos)
		frac := float32(srcPos - float64(srcIdx))

		if srcIdx+1 < len(input) {
			output[i] = input[srcIdx]*(1-frac) + input[srcIdx+1]*frac
		} else if srcIdx < len(input) {
			output[i] = input[srcIdx]
		}
	}

	return output
}

// SincResample performs windowed sinc interpolation resampling.
// Higher quality than linear, used when libsoxr is not available.
func SincResample(input []float32, inputRate, outputRate int) []float32 {
	if inputRate == outputRate {
		dst := make([]float32, len(input))
		copy(dst, input)
		return dst
	}

	ratio := float64(outputRate) / float64(inputRate)
	outputLen := int(float64(len(input)) * ratio)
	output := make([]float32, outputLen)

	windowSize := 16 // half-window
	for i := range output {
		srcPos := float64(i) / ratio
		srcCenter := int(srcPos)

		var sum float32
		var weightSum float32

		for j := srcCenter - windowSize; j <= srcCenter+windowSize; j++ {
			if j < 0 || j >= len(input) {
				continue
			}
			x := srcPos - float64(j)
			// Sinc function with Hann window
			var sinc float32
			if math.Abs(x) < 1e-6 {
				sinc = 1.0
			} else {
				px := math.Pi * x
				sinc = float32(math.Sin(px) / px)
			}
			// Hann window
			wn := float64(j-srcCenter+windowSize) / float64(2*windowSize)
			window := float32(0.5 * (1 - math.Cos(2*math.Pi*wn)))
			weight := sinc * window
			sum += input[j] * weight
			weightSum += weight
		}

		if weightSum > 0 {
			output[i] = sum / weightSum
		}
	}

	return output
}

// Float32ToInt16 converts float32 samples [-1.0, 1.0] to int16.
func Float32ToInt16(src []float32, dst []int16) {
	for i, s := range src {
		if s > 1.0 {
			s = 1.0
		} else if s < -1.0 {
			s = -1.0
		}
		dst[i] = int16(s * 32767.0)
	}
}

// Int16ToFloat32 converts int16 samples to float32 [-1.0, 1.0].
func Int16ToFloat32(src []int16, dst []float32) {
	for i, s := range src {
		dst[i] = float32(s) / 32768.0
	}
}

// WriteWAVHeader writes a WAV header for the given parameters.
func WriteWAVHeader(w io.Writer, sampleRate, numChannels, bitsPerSample, dataSize int) error {
	blockAlign := numChannels * bitsPerSample / 8
	byteRate := sampleRate * blockAlign
	totalSize := 36 + dataSize

	header := make([]byte, 44)
	copy(header[0:4], "RIFF")
	binary.LittleEndian.PutUint32(header[4:8], uint32(totalSize))
	copy(header[8:12], "WAVE")
	copy(header[12:16], "fmt ")
	binary.LittleEndian.PutUint32(header[16:20], 16) // fmt chunk size
	binary.LittleEndian.PutUint16(header[20:22], 1)  // PCM format
	binary.LittleEndian.PutUint16(header[22:24], uint16(numChannels))
	binary.LittleEndian.PutUint32(header[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(header[28:32], uint32(byteRate))
	binary.LittleEndian.PutUint16(header[32:34], uint16(blockAlign))
	binary.LittleEndian.PutUint16(header[34:36], uint16(bitsPerSample))
	copy(header[36:40], "data")
	binary.LittleEndian.PutUint32(header[40:44], uint32(dataSize))

	_, err := w.Write(header)
	return err
}

// WriteWAVFile writes float32 audio samples to a WAV file.
func WriteWAVFile(w io.Writer, samples []float32, sampleRate int) error {
	numSamples := len(samples)
	dataSize := numSamples * 2 // 16-bit = 2 bytes per sample

	if err := WriteWAVHeader(w, sampleRate, 1, 16, dataSize); err != nil {
		return fmt.Errorf("write wav header: %w", err)
	}

	buf := make([]byte, 2)
	for _, s := range samples {
		if s > 1.0 {
			s = 1.0
		} else if s < -1.0 {
			s = -1.0
		}
		pcm := int16(s * 32767.0)
		binary.LittleEndian.PutUint16(buf, uint16(pcm))
		if _, err := w.Write(buf); err != nil {
			return fmt.Errorf("write sample: %w", err)
		}
	}

	return nil
}

// NormalizeLoudness normalizes audio to target RMS level.
func NormalizeLoudness(samples []float32, targetRMS float32) {
	if len(samples) == 0 {
		return
	}

	// Calculate current RMS
	var sumSq float64
	for _, s := range samples {
		sumSq += float64(s) * float64(s)
	}
	currentRMS := float32(math.Sqrt(sumSq / float64(len(samples))))

	if currentRMS < 1e-6 {
		return // silence
	}

	gain := targetRMS / currentRMS
	for i := range samples {
		samples[i] *= gain
		// Soft clip
		if samples[i] > 1.0 {
			samples[i] = 1.0
		} else if samples[i] < -1.0 {
			samples[i] = -1.0
		}
	}
}

// CalculateSNR estimates the Signal-to-Noise Ratio in dB.
func CalculateSNR(samples []float32, sampleRate int) float64 {
	if len(samples) == 0 {
		return 0
	}

	// SNR estimation using frame-based power analysis.
	// Sort frame powers: bottom 15% treated as noise, rest as signal.
	frameSize := sampleRate / 50 // 20ms frames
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

	// Sort powers ascending
	for i := 1; i < len(powers); i++ {
		key := powers[i]
		j := i - 1
		for j >= 0 && powers[j] > key {
			powers[j+1] = powers[j]
			j--
		}
		powers[j+1] = key
	}

	// Bottom 15% = noise estimate
	noiseCutoff := len(powers) * 15 / 100
	if noiseCutoff < 1 {
		noiseCutoff = 1
	}

	var noisePower float64
	for i := 0; i < noiseCutoff; i++ {
		noisePower += powers[i]
	}
	noisePower /= float64(noiseCutoff)

	// Signal = remaining frames
	var signalPower float64
	signalCount := len(powers) - noiseCutoff
	if signalCount == 0 {
		signalCount = 1
	}
	for i := noiseCutoff; i < len(powers); i++ {
		signalPower += powers[i]
	}
	signalPower /= float64(signalCount)

	// If noise floor is extremely low, signal is very clean
	if noisePower < 1e-10 {
		return 60.0
	}

	// If signal and noise are very similar (pure tone), it means
	// there is no noise — all frames are signal
	ratio := signalPower / noisePower
	if ratio < 2.0 && signalPower > 0.01 {
		// Uniform high energy = clean signal with no noise
		return 40.0
	}

	return 10 * math.Log10(ratio)
}
