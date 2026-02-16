// Package pool provides sync.Pool-backed buffer pools for reducing GC pressure.
// All audio processing hot-paths should acquire and release buffers from these pools.
package pool

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"sync"
)

// Float32Pool manages reusable []float32 slices for audio sample buffers.
type Float32Pool struct {
	pool sync.Pool
	size int
}

// NewFloat32Pool creates a pool of float32 slices with the given default capacity.
func NewFloat32Pool(defaultCap int) *Float32Pool {
	return &Float32Pool{
		size: defaultCap,
		pool: sync.Pool{
			New: func() interface{} {
				s := make([]float32, 0, defaultCap)
				return &s
			},
		},
	}
}

// Get acquires a float32 slice from the pool (length=0, cap=defaultCap).
func (p *Float32Pool) Get() *[]float32 {
	s := p.pool.Get().(*[]float32)
	*s = (*s)[:0]
	return s
}

// GetSized acquires a float32 slice from the pool with a specific length.
func (p *Float32Pool) GetSized(n int) *[]float32 {
	s := p.pool.Get().(*[]float32)
	if cap(*s) < n {
		*s = make([]float32, n)
	} else {
		*s = (*s)[:n]
	}
	return s
}

// Put returns a float32 slice to the pool.
func (p *Float32Pool) Put(s *[]float32) {
	if s == nil {
		return
	}
	p.pool.Put(s)
}

// BytePool manages reusable []byte slices for WAV/PCM buffers.
type BytePool struct {
	pool sync.Pool
	size int
}

// NewBytePool creates a pool of byte slices with the given default capacity.
func NewBytePool(defaultCap int) *BytePool {
	return &BytePool{
		size: defaultCap,
		pool: sync.Pool{
			New: func() interface{} {
				s := make([]byte, 0, defaultCap)
				return &s
			},
		},
	}
}

// Get acquires a byte slice from the pool (length=0).
func (p *BytePool) Get() *[]byte {
	s := p.pool.Get().(*[]byte)
	*s = (*s)[:0]
	return s
}

// GetSized acquires a byte slice from the pool with a specific length.
func (p *BytePool) GetSized(n int) *[]byte {
	s := p.pool.Get().(*[]byte)
	if cap(*s) < n {
		*s = make([]byte, n)
	} else {
		*s = (*s)[:n]
	}
	return s
}

// Put returns a byte slice to the pool.
func (p *BytePool) Put(s *[]byte) {
	if s == nil {
		return
	}
	p.pool.Put(s)
}

// ---- Shared WAV Utilities ----
// These replace the duplicate readWAVToFloat32 in engine.go and readWAVSamples in server.go

// WAVInfo holds metadata parsed from a WAV file header.
type WAVInfo struct {
	SampleRate    int
	NumChannels   int
	BitsPerSample int
	DataOffset    int
	DataSize      int
}

// ReadWAVFile reads a WAV file and returns float32 samples, sample rate, and any error.
// This is the single canonical WAV reader—use everywhere instead of duplicated versions.
func ReadWAVFile(path string) ([]float32, int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, fmt.Errorf("read WAV file: %w", err)
	}

	return ParseWAVBytes(data)
}

// ParseWAVBytes parses WAV data from a byte slice and returns float32 samples + sample rate.
func ParseWAVBytes(data []byte) ([]float32, int, error) {
	if len(data) < 44 {
		return nil, 0, fmt.Errorf("WAV data too small: %d bytes", len(data))
	}

	if string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, 0, fmt.Errorf("not a valid WAV file")
	}

	info, err := parseWAVHeader(data)
	if err != nil {
		return nil, 0, err
	}

	// Extract PCM samples
	if info.DataOffset+info.DataSize > len(data) {
		info.DataSize = len(data) - info.DataOffset
	}

	bytesPerSample := info.BitsPerSample / 8
	if bytesPerSample == 0 {
		bytesPerSample = 2
	}
	numSamples := info.DataSize / bytesPerSample

	samples := make([]float32, numSamples)
	switch info.BitsPerSample {
	case 16:
		for i := 0; i < numSamples; i++ {
			offset := info.DataOffset + i*2
			if offset+2 > len(data) {
				break
			}
			sample16 := int16(binary.LittleEndian.Uint16(data[offset : offset+2]))
			samples[i] = float32(sample16) / 32768.0
		}
	case 24:
		for i := 0; i < numSamples; i++ {
			offset := info.DataOffset + i*3
			if offset+3 > len(data) {
				break
			}
			// 24-bit little-endian signed
			val := int32(data[offset]) | int32(data[offset+1])<<8 | int32(data[offset+2])<<16
			if val&0x800000 != 0 {
				val |= -1 << 24 // sign extend
			}
			samples[i] = float32(val) / 8388608.0
		}
	case 32:
		for i := 0; i < numSamples; i++ {
			offset := info.DataOffset + i*4
			if offset+4 > len(data) {
				break
			}
			bits := binary.LittleEndian.Uint32(data[offset : offset+4])
			samples[i] = math.Float32frombits(bits)
		}
	default:
		// Assume 16-bit
		for i := 0; i < numSamples; i++ {
			offset := info.DataOffset + i*2
			if offset+2 > len(data) {
				break
			}
			sample16 := int16(binary.LittleEndian.Uint16(data[offset : offset+2]))
			samples[i] = float32(sample16) / 32768.0
		}
	}

	return samples, info.SampleRate, nil
}

// parseWAVHeader parses WAV header and finds the data chunk.
func parseWAVHeader(data []byte) (*WAVInfo, error) {
	info := &WAVInfo{
		SampleRate:    int(binary.LittleEndian.Uint32(data[24:28])),
		NumChannels:   int(binary.LittleEndian.Uint16(data[22:24])),
		BitsPerSample: int(binary.LittleEndian.Uint16(data[34:36])),
	}

	// Find "data" chunk (handles variable header sizes)
	for i := 12; i < len(data)-8; {
		chunkID := string(data[i : i+4])
		chunkSize := int(binary.LittleEndian.Uint32(data[i+4 : i+8]))
		if chunkID == "data" {
			info.DataOffset = i + 8
			info.DataSize = chunkSize
			return info, nil
		}
		i += 8 + chunkSize
		if i%2 != 0 {
			i++ // WAV chunks are word-aligned
		}
	}

	return nil, fmt.Errorf("no data chunk found in WAV")
}
