// Package audio - Resampler provides high-quality audio resampling.
// Uses libsoxr via cgo when available, falls back to pure-Go sinc interpolation.
package audio

// Resampler performs sample rate conversion.
type Resampler struct {
	inputRate  int
	outputRate int
	quality    ResamplerQuality
	useSoxr    bool
}

// ResamplerQuality defines resampling quality levels.
type ResamplerQuality int

const (
	QualityQuick    ResamplerQuality = iota // Fastest, lowest quality
	QualityLow                              // Low quality
	QualityMedium                           // Medium quality
	QualityHigh                             // High quality (default)
	QualityVeryHigh                         // Best quality, slowest
)

// NewResampler creates a new resampler.
func NewResampler(inputRate, outputRate int, quality ResamplerQuality) *Resampler {
	return &Resampler{
		inputRate:  inputRate,
		outputRate: outputRate,
		quality:    quality,
		useSoxr:    false, // Set true when soxr is available via cgo
	}
}

// Process resamples audio from inputRate to outputRate.
func (r *Resampler) Process(input []float32) []float32 {
	if r.inputRate == r.outputRate {
		dst := make([]float32, len(input))
		copy(dst, input)
		return dst
	}

	// Use sinc resampler (pure Go fallback)
	// In production, this would use libsoxr via cgo for higher quality
	if r.quality >= QualityHigh {
		return SincResample(input, r.inputRate, r.outputRate)
	}
	return LinearResample(input, r.inputRate, r.outputRate)
}

// ProcessInPlace resamples audio, writing to the provided output buffer.
// Returns the number of output samples written.
func (r *Resampler) ProcessInPlace(input []float32, output []float32) int {
	if r.inputRate == r.outputRate {
		n := copy(output, input)
		return n
	}

	result := r.Process(input)
	n := copy(output, result)
	return n
}

// OutputSamples calculates the expected number of output samples.
func (r *Resampler) OutputSamples(inputSamples int) int {
	return int(float64(inputSamples) * float64(r.outputRate) / float64(r.inputRate))
}

// Close releases resampler resources.
func (r *Resampler) Close() {
	// Cleanup soxr handle if using cgo
}

// ParseResamplerQuality converts a string quality name to ResamplerQuality.
func ParseResamplerQuality(s string) ResamplerQuality {
	switch s {
	case "quick":
		return QualityQuick
	case "lq":
		return QualityLow
	case "mq":
		return QualityMedium
	case "hq":
		return QualityHigh
	case "vhq":
		return QualityVeryHigh
	default:
		return QualityHigh
	}
}
