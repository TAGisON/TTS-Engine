package audio

import (
	"sync"
	"sync/atomic"
)

// RingBuffer is a lock-free single-producer multi-consumer ring buffer
// for audio sample chunks. It uses atomic operations for thread-safe
// access without mutex contention on the hot path.
type RingBuffer struct {
	slots    []AudioChunk
	capacity int
	mask     int

	// Atomic indices (cache-line padded)
	writeIdx atomic.Int64
	_pad1    [56]byte //nolint:unused // cache line padding
	readIdx  atomic.Int64
	_pad2    [56]byte //nolint:unused // cache line padding

	// Backpressure
	policy   BackpressurePolicy
	dropCnt  atomic.Int64
	rejectCn atomic.Int64

	// Pool for chunk recycling
	pool sync.Pool
}

// AudioChunk represents a chunk of audio samples with metadata.
type AudioChunk struct {
	Samples    []float32
	SampleRate int
	Timestamp  int64 // nanosecond timestamp
	SeqNum     uint32
	Final      bool // last chunk in stream
	RequestID  string
}

// BackpressurePolicy defines how the ring buffer handles overflow.
type BackpressurePolicy int

const (
	// PolicyBoundedReject rejects new items when buffer is full.
	PolicyBoundedReject BackpressurePolicy = iota
	// PolicyBoundedDropOldest drops the oldest item when buffer is full.
	PolicyBoundedDropOldest
	// PolicyUnboundedWarn allows unbounded growth with warnings.
	PolicyUnboundedWarn
)

// NewRingBuffer creates a new ring buffer with the given capacity.
// Capacity must be a power of 2.
func NewRingBuffer(capacity int, policy BackpressurePolicy) *RingBuffer {
	// Round up to power of 2
	cap := 1
	for cap < capacity {
		cap <<= 1
	}

	rb := &RingBuffer{
		slots:    make([]AudioChunk, cap),
		capacity: cap,
		mask:     cap - 1,
		policy:   policy,
	}
	rb.pool.New = func() interface{} {
		return make([]float32, 0, 4096)
	}
	return rb
}

// Write adds a chunk to the ring buffer.
// Returns false if the buffer is full and policy is bounded-reject.
func (rb *RingBuffer) Write(chunk AudioChunk) bool {
	for {
		writePos := rb.writeIdx.Load()
		readPos := rb.readIdx.Load()

		// Check if full
		if writePos-readPos >= int64(rb.capacity) {
			switch rb.policy {
			case PolicyBoundedReject:
				rb.rejectCn.Add(1)
				return false
			case PolicyBoundedDropOldest:
				// Advance read pointer to drop oldest
				rb.readIdx.Add(1)
				rb.dropCnt.Add(1)
			case PolicyUnboundedWarn:
				// Allow write (may overwrite)
			}
		}

		// Try to claim write slot
		if rb.writeIdx.CompareAndSwap(writePos, writePos+1) {
			idx := int(writePos) & rb.mask
			rb.slots[idx] = chunk
			return true
		}
		// CAS failed, retry
	}
}

// Read retrieves and removes a chunk from the ring buffer.
// Returns false if the buffer is empty.
func (rb *RingBuffer) Read() (AudioChunk, bool) {
	for {
		readPos := rb.readIdx.Load()
		writePos := rb.writeIdx.Load()

		if readPos >= writePos {
			return AudioChunk{}, false // empty
		}

		if rb.readIdx.CompareAndSwap(readPos, readPos+1) {
			idx := int(readPos) & rb.mask
			chunk := rb.slots[idx]
			// Zero out slot to allow GC
			rb.slots[idx] = AudioChunk{}
			return chunk, true
		}
		// CAS failed, retry
	}
}

// Len returns the current number of items in the buffer.
func (rb *RingBuffer) Len() int {
	w := rb.writeIdx.Load()
	r := rb.readIdx.Load()
	diff := w - r
	if diff < 0 {
		return 0
	}
	return int(diff)
}

// Cap returns the buffer capacity.
func (rb *RingBuffer) Cap() int {
	return rb.capacity
}

// DroppedCount returns the number of dropped items (drop-oldest policy).
func (rb *RingBuffer) DroppedCount() int64 {
	return rb.dropCnt.Load()
}

// RejectedCount returns the number of rejected items (bounded-reject policy).
func (rb *RingBuffer) RejectedCount() int64 {
	return rb.rejectCn.Load()
}

// Reset clears the buffer.
func (rb *RingBuffer) Reset() {
	rb.writeIdx.Store(0)
	rb.readIdx.Store(0)
	for i := range rb.slots {
		rb.slots[i] = AudioChunk{}
	}
}

// AllocSamples gets a sample slice from the pool.
func (rb *RingBuffer) AllocSamples(size int) []float32 {
	buf := rb.pool.Get().([]float32)
	if cap(buf) < size {
		return make([]float32, size)
	}
	return buf[:size]
}

// FreeSamples returns a sample slice to the pool.
func (rb *RingBuffer) FreeSamples(buf []float32) {
	rb.pool.Put(buf[:0])
}
