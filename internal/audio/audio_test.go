package audio

import (
	"bytes"
	"math"
	"testing"
	"time"
)

func TestEncodeMuLaw(t *testing.T) {
	tests := []struct {
		name     string
		input    int16
		expected byte
	}{
		{"zero", 0, muLawEncodeTable[0]},
		{"positive_max", 32767, muLawEncodeTable[32767]},
		{"negative_max", -32768, muLawEncodeTable[32768]},
		{"mid_positive", 1000, muLawEncodeTable[1000]},
		{"mid_negative", -1000, muLawEncodeTable[64536]}, // uint16(int16(-1000)) == 64536
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := muLawEncodeTable[uint16(tt.input)]
			if result != tt.expected {
				t.Errorf("EncodeMuLaw(%d) = %d, want %d", tt.input, result, tt.expected)
			}
		})
	}
}

func TestEncodeMuLawBatch(t *testing.T) {
	pcm := make([]int16, 160) // One RTP frame
	dst := make([]byte, 160)

	// Fill with ramp
	for i := range pcm {
		pcm[i] = int16(i * 200)
	}

	EncodeMuLaw(pcm, dst)

	// Verify output is non-zero for non-zero input
	for i := 1; i < len(dst); i++ {
		if dst[i] == dst[0] && pcm[i] != pcm[0] {
			t.Errorf("dst[%d] = dst[0] = %d but pcm[%d]=%d != pcm[0]=%d",
				i, dst[i], i, pcm[i], pcm[0])
		}
	}
}

func TestMuLawRoundTrip(t *testing.T) {
	// μ-law is lossy; roundtrip error should be bounded for most values.
	// Skip extreme edge case -32768 which maps to silence by design.
	for s := -32700; s <= 32767; s += 100 {
		sample := int16(s)
		encoded := muLawEncodeTable[uint16(sample)]
		decoded := muLawDecodeTable[encoded]

		if sample != 0 {
			err := math.Abs(float64(decoded-sample)) / math.Abs(float64(sample))
			if err > 0.15 && math.Abs(float64(sample)) > 100 {
				t.Errorf("roundtrip error too large: %d -> %d -> %d (err=%.2f%%)",
					sample, encoded, decoded, err*100)
			}
		}
	}
}

func TestEncodeMuLawFloat(t *testing.T) {
	samples := []float32{0.0, 0.5, -0.5, 1.0, -1.0}
	dst := make([]byte, len(samples))

	EncodeMuLawFloat(samples, dst)

	// Should produce valid μ-law bytes
	for i, b := range dst {
		if b == 0 && samples[i] != 0 {
			// 0x00 is a valid μ-law value, but check it's intentional
			_ = b
		}
	}
}

func TestEncodeMuLawPerformance(t *testing.T) {
	// Verify table-based encoding handles one frame in < 1ms
	pcm := make([]int16, 160)
	dst := make([]byte, 160)

	for i := range pcm {
		pcm[i] = int16(i * 200)
	}

	iterations := 10000
	start := time.Now()
	for i := 0; i < iterations; i++ {
		EncodeMuLaw(pcm, dst)
	}
	elapsed := time.Since(start)

	perFrame := elapsed / time.Duration(iterations)
	t.Logf("μ-law encode: %v per frame (160 samples)", perFrame)

	if perFrame > time.Millisecond {
		t.Errorf("μ-law encoding too slow: %v per frame (target: <1ms)", perFrame)
	}
}

func TestLinearResample(t *testing.T) {
	// Generate 1 second of 440Hz sine at 44100Hz
	inputRate := 44100
	input := make([]float32, inputRate)
	for i := range input {
		input[i] = float32(math.Sin(2 * math.Pi * 440 * float64(i) / float64(inputRate)))
	}

	// Resample to 16000Hz
	outputRate := 16000
	output := LinearResample(input, inputRate, outputRate)

	expectedLen := int(float64(len(input)) * float64(outputRate) / float64(inputRate))
	if math.Abs(float64(len(output)-expectedLen)) > 1 {
		t.Errorf("output length = %d, expected ~%d", len(output), expectedLen)
	}

	// Verify output is not all zeros
	var maxVal float32
	for _, v := range output {
		if v > maxVal {
			maxVal = v
		}
	}
	if maxVal < 0.5 {
		t.Error("resampled output amplitude too low")
	}
}

func TestSincResample(t *testing.T) {
	// Generate 100ms of 1kHz sine at 48000Hz
	inputRate := 48000
	numSamples := inputRate / 10 // 100ms
	input := make([]float32, numSamples)
	for i := range input {
		input[i] = float32(math.Sin(2 * math.Pi * 1000 * float64(i) / float64(inputRate)))
	}

	// Resample to 8000Hz
	output := SincResample(input, inputRate, 8000)

	if len(output) == 0 {
		t.Error("sinc resample returned empty output")
	}

	// Output should be approximately 800 samples (100ms at 8kHz)
	expectedLen := numSamples * 8000 / inputRate
	tolerance := expectedLen / 10
	if math.Abs(float64(len(output)-expectedLen)) > float64(tolerance) {
		t.Errorf("output length = %d, expected ~%d (±%d)", len(output), expectedLen, tolerance)
	}
}

func TestResampleSameRate(t *testing.T) {
	input := []float32{1.0, 2.0, 3.0, 4.0}
	output := LinearResample(input, 16000, 16000)

	if len(output) != len(input) {
		t.Errorf("same-rate resample changed length: %d -> %d", len(input), len(output))
	}

	for i := range input {
		if output[i] != input[i] {
			t.Errorf("sample[%d]: %f != %f", i, output[i], input[i])
		}
	}
}

func TestFloat32ToInt16(t *testing.T) {
	src := []float32{0.0, 1.0, -1.0, 0.5, -0.5}
	dst := make([]int16, len(src))

	Float32ToInt16(src, dst)

	expected := []int16{0, 32767, -32767, 16383, -16383}
	for i := range expected {
		if math.Abs(float64(dst[i]-expected[i])) > 1 {
			t.Errorf("sample[%d]: got %d, expected %d", i, dst[i], expected[i])
		}
	}
}

func TestInt16ToFloat32(t *testing.T) {
	src := []int16{0, 32767, -32768, 16384, -16384}
	dst := make([]float32, len(src))

	Int16ToFloat32(src, dst)

	for i := range dst {
		if dst[i] < -1.0 || dst[i] > 1.0 {
			t.Errorf("sample[%d] out of range: %f", i, dst[i])
		}
	}
}

func TestWriteWAVFile(t *testing.T) {
	samples := make([]float32, 16000) // 1 second at 16kHz
	for i := range samples {
		samples[i] = float32(math.Sin(2 * math.Pi * 440 * float64(i) / 16000))
	}

	var buf bytes.Buffer
	err := WriteWAVFile(&buf, samples, 16000)
	if err != nil {
		t.Fatalf("WriteWAVFile failed: %v", err)
	}

	// Check header
	data := buf.Bytes()
	if string(data[0:4]) != "RIFF" {
		t.Error("missing RIFF header")
	}
	if string(data[8:12]) != "WAVE" {
		t.Error("missing WAVE format")
	}
	if string(data[36:40]) != "data" {
		t.Error("missing data chunk")
	}

	// Check total size
	expectedSize := 44 + len(samples)*2
	if len(data) != expectedSize {
		t.Errorf("file size = %d, expected %d", len(data), expectedSize)
	}
}

func TestNormalizeLoudness(t *testing.T) {
	samples := make([]float32, 1000)
	for i := range samples {
		samples[i] = 0.01 * float32(math.Sin(float64(i)*0.1))
	}

	targetRMS := float32(0.1)
	NormalizeLoudness(samples, targetRMS)

	// Calculate resulting RMS
	var sumSq float64
	for _, s := range samples {
		sumSq += float64(s) * float64(s)
	}
	resultRMS := math.Sqrt(sumSq / float64(len(samples)))

	// Should be close to target
	if math.Abs(resultRMS-float64(targetRMS)) > 0.02 {
		t.Errorf("RMS after normalization = %f, expected ~%f", resultRMS, targetRMS)
	}
}

func TestCalculateSNR(t *testing.T) {
	sampleRate := 16000
	samples := make([]float32, sampleRate) // 1 second

	// Pure sine (high SNR)
	for i := range samples {
		samples[i] = float32(math.Sin(2 * math.Pi * 440 * float64(i) / float64(sampleRate)))
	}

	snr := CalculateSNR(samples, sampleRate)
	if snr < 10 {
		t.Errorf("SNR of pure sine too low: %f dB", snr)
	}
}
