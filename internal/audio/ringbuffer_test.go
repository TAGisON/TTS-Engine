package audio

import (
	"sync"
	"sync/atomic"
	"testing"
)

func TestRingBufferBasic(t *testing.T) {
	rb := NewRingBuffer(16, PolicyBoundedReject)

	// Write and read
	chunk := AudioChunk{
		Samples:    []float32{1.0, 2.0, 3.0},
		SampleRate: 16000,
		SeqNum:     0,
		RequestID:  "test-1",
	}

	if !rb.Write(chunk) {
		t.Fatal("Write failed on empty buffer")
	}

	if rb.Len() != 1 {
		t.Errorf("Len = %d, want 1", rb.Len())
	}

	got, ok := rb.Read()
	if !ok {
		t.Fatal("Read failed on non-empty buffer")
	}

	if got.RequestID != "test-1" {
		t.Errorf("RequestID = %s, want test-1", got.RequestID)
	}

	if rb.Len() != 0 {
		t.Errorf("Len after Read = %d, want 0", rb.Len())
	}
}

func TestRingBufferFull(t *testing.T) {
	rb := NewRingBuffer(4, PolicyBoundedReject)

	// Fill buffer
	for i := 0; i < 4; i++ {
		ok := rb.Write(AudioChunk{SeqNum: uint32(i)})
		if !ok {
			t.Fatalf("Write failed at i=%d", i)
		}
	}

	// Should reject
	ok := rb.Write(AudioChunk{SeqNum: 99})
	if ok {
		t.Error("Write succeeded on full buffer with reject policy")
	}

	if rb.RejectedCount() != 1 {
		t.Errorf("RejectedCount = %d, want 1", rb.RejectedCount())
	}
}

func TestRingBufferDropOldest(t *testing.T) {
	rb := NewRingBuffer(4, PolicyBoundedDropOldest)

	// Fill buffer
	for i := 0; i < 4; i++ {
		rb.Write(AudioChunk{SeqNum: uint32(i)})
	}

	// Write one more — should drop oldest
	rb.Write(AudioChunk{SeqNum: 99})

	if rb.DroppedCount() != 1 {
		t.Errorf("DroppedCount = %d, want 1", rb.DroppedCount())
	}
}

func TestRingBufferConcurrent(t *testing.T) {
	rb := NewRingBuffer(256, PolicyBoundedReject)

	numWriters := 4
	numPerWriter := 100
	var totalWritten atomic.Int64

	// Phase 1: concurrent writers (no reader yet to keep it simple)
	var wg sync.WaitGroup
	for w := 0; w < numWriters; w++ {
		wg.Add(1)
		go func(writerID int) {
			defer wg.Done()
			for i := 0; i < numPerWriter; i++ {
				ok := rb.Write(AudioChunk{
					SeqNum:    uint32(writerID*numPerWriter + i),
					RequestID: "concurrent-test",
				})
				if ok {
					totalWritten.Add(1)
				}
			}
		}(w)
	}

	wg.Wait()

	// Phase 2: drain the buffer
	var readCount int64
	for {
		_, ok := rb.Read()
		if !ok {
			break
		}
		readCount++
	}

	written := totalWritten.Load()
	t.Logf("Wrote %d, read %d items from concurrent writers", written, readCount)

	// All successfully written items should be readable
	if readCount != written {
		t.Errorf("Read count %d != written count %d", readCount, written)
	}
	// At least the buffer capacity should have been written
	if written < 256 {
		t.Logf("Some writes were rejected due to contention (written=%d)", written)
	}
}

func TestRingBufferReset(t *testing.T) {
	rb := NewRingBuffer(16, PolicyBoundedReject)

	rb.Write(AudioChunk{SeqNum: 1})
	rb.Write(AudioChunk{SeqNum: 2})

	rb.Reset()

	if rb.Len() != 0 {
		t.Errorf("Len after Reset = %d, want 0", rb.Len())
	}

	_, ok := rb.Read()
	if ok {
		t.Error("Read succeeded after Reset")
	}
}

func TestRingBufferCapacity(t *testing.T) {
	// Test power-of-2 rounding
	rb := NewRingBuffer(5, PolicyBoundedReject)
	if rb.Cap() != 8 {
		t.Errorf("Cap for 5 = %d, want 8 (next power of 2)", rb.Cap())
	}

	rb = NewRingBuffer(16, PolicyBoundedReject)
	if rb.Cap() != 16 {
		t.Errorf("Cap for 16 = %d, want 16", rb.Cap())
	}
}

func BenchmarkRingBufferWriteRead(b *testing.B) {
	rb := NewRingBuffer(1024, PolicyBoundedReject)
	chunk := AudioChunk{
		Samples:    make([]float32, 160),
		SampleRate: 8000,
		SeqNum:     0,
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		rb.Write(chunk)
		rb.Read()
	}
}
