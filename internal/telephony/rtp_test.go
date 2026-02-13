package telephony

import (
	"testing"
)

func TestRTPFramerBasic(t *testing.T) {
	framer := NewRTPFramer(0x12345678)

	payload := make([]byte, 160) // One 20ms PCMU frame
	for i := range payload {
		payload[i] = byte(i)
	}

	pkt := framer.Frame(payload, true)

	// Check header
	if pkt.Raw[0]>>6 != 2 {
		t.Errorf("RTP version = %d, want 2", pkt.Raw[0]>>6)
	}

	// Marker bit should be set
	if pkt.Raw[1]&0x80 == 0 {
		t.Error("marker bit not set on first packet")
	}

	// Payload type should be 0 (PCMU)
	if pkt.Raw[1]&0x7F != 0 {
		t.Errorf("payload type = %d, want 0", pkt.Raw[1]&0x7F)
	}

	// Packet size = 12 (header) + 160 (payload)
	if len(pkt.Raw) != 172 {
		t.Errorf("packet size = %d, want 172", len(pkt.Raw))
	}

	// Payload should match
	for i := range payload {
		if pkt.Raw[12+i] != payload[i] {
			t.Errorf("payload[%d] = %d, want %d", i, pkt.Raw[12+i], payload[i])
			break
		}
	}
}

func TestRTPFramerSequence(t *testing.T) {
	framer := NewRTPFramer(0x12345678)

	payload := make([]byte, 160)

	// Frame multiple packets and verify sequence numbers increment
	pkt1 := framer.Frame(payload, true)
	pkt2 := framer.Frame(payload, false)
	pkt3 := framer.Frame(payload, false)

	seq1 := uint16(pkt1.Raw[2])<<8 | uint16(pkt1.Raw[3])
	seq2 := uint16(pkt2.Raw[2])<<8 | uint16(pkt2.Raw[3])
	seq3 := uint16(pkt3.Raw[2])<<8 | uint16(pkt3.Raw[3])

	if seq2 != seq1+1 {
		t.Errorf("seq2 = %d, want %d", seq2, seq1+1)
	}
	if seq3 != seq1+2 {
		t.Errorf("seq3 = %d, want %d", seq3, seq1+2)
	}
}

func TestRTPFramerTimestamp(t *testing.T) {
	framer := NewRTPFramer(0x12345678)
	payload := make([]byte, 160)

	pkt1 := framer.Frame(payload, true)
	pkt2 := framer.Frame(payload, false)

	ts1 := uint32(pkt1.Raw[4])<<24 | uint32(pkt1.Raw[5])<<16 | uint32(pkt1.Raw[6])<<8 | uint32(pkt1.Raw[7])
	ts2 := uint32(pkt2.Raw[4])<<24 | uint32(pkt2.Raw[5])<<16 | uint32(pkt2.Raw[6])<<8 | uint32(pkt2.Raw[7])

	// Timestamp should advance by 160 (one frame)
	if ts2-ts1 != 160 {
		t.Errorf("timestamp delta = %d, want 160", ts2-ts1)
	}
}

func TestRTPFramerSSRC(t *testing.T) {
	framer := NewRTPFramer(0xDEADBEEF)
	payload := make([]byte, 160)

	pkt := framer.Frame(payload, false)

	ssrc := uint32(pkt.Raw[8])<<24 | uint32(pkt.Raw[9])<<16 | uint32(pkt.Raw[10])<<8 | uint32(pkt.Raw[11])

	if ssrc != 0xDEADBEEF {
		t.Errorf("SSRC = 0x%08X, want 0xDEADBEEF", ssrc)
	}
}

func TestRTPFrameAudio(t *testing.T) {
	framer := NewRTPFramer(0x12345678)

	// Generate 100ms of audio at 16kHz (1600 samples)
	samples := make([]float32, 1600)
	for i := range samples {
		samples[i] = float32(i) / float32(len(samples))
	}

	packets := framer.FrameAudio(samples, 16000)

	// 1600 samples at 16kHz → 800 samples at 8kHz → 5 frames (160 each)
	expectedFrames := 800 / 160
	if len(packets) != expectedFrames {
		t.Errorf("got %d packets, want %d", len(packets), expectedFrames)
	}

	// First packet should have marker bit
	if len(packets) > 0 && packets[0].Raw[1]&0x80 == 0 {
		t.Error("first packet missing marker bit")
	}

	// Subsequent packets should not
	for i := 1; i < len(packets); i++ {
		if packets[i].Raw[1]&0x80 != 0 {
			t.Errorf("packet %d has marker bit set", i)
		}
	}
}

func TestRTPFramerAutoSSRC(t *testing.T) {
	framer := NewRTPFramer(0) // auto-generate

	payload := make([]byte, 160)
	pkt := framer.Frame(payload, false)

	ssrc := uint32(pkt.Raw[8])<<24 | uint32(pkt.Raw[9])<<16 | uint32(pkt.Raw[10])<<8 | uint32(pkt.Raw[11])
	if ssrc == 0 {
		t.Error("auto-generated SSRC should not be 0")
	}
}

func TestGenerateSDP(t *testing.T) {
	sdp := GenerateSDP("192.168.1.100", 0x12345678)

	if len(sdp) == 0 {
		t.Error("SDP is empty")
	}

	// Check required SDP fields
	requiredFields := []string{
		"v=0",
		"m=audio",
		"a=rtpmap:0 PCMU/8000",
		"a=ptime:20",
	}

	for _, field := range requiredFields {
		found := false
		for _, line := range splitLines(sdp) {
			if line == field || containsStr(line, field) {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("SDP missing required field: %s", field)
		}
	}
}

func TestRTPPacketSize(t *testing.T) {
	framer := NewRTPFramer(0x12345678)

	// PCMU: 20ms at 8kHz = 160 bytes payload + 12 bytes header = 172 bytes
	payload := make([]byte, 160)
	pkt := framer.Frame(payload, false)

	if len(pkt.Raw) != 172 {
		t.Errorf("RTP packet size = %d, want 172 (12 header + 160 payload)", len(pkt.Raw))
	}
}

func BenchmarkRTPFrame(b *testing.B) {
	framer := NewRTPFramer(0x12345678)
	payload := make([]byte, 160)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		framer.Frame(payload, false)
	}
}

func BenchmarkRTPFrameAudio(b *testing.B) {
	framer := NewRTPFramer(0x12345678)
	// 20ms at 22050Hz
	samples := make([]float32, 441)
	for i := range samples {
		samples[i] = 0.5
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		framer.FrameAudio(samples, 22050)
	}
}

// helpers

func splitLines(s string) []string {
	var lines []string
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '\n' || s[i] == '\r' {
			if i > start {
				line := s[start:i]
				if len(line) > 0 && line[len(line)-1] == '\r' {
					line = line[:len(line)-1]
				}
				lines = append(lines, line)
			}
			start = i + 1
		}
	}
	if start < len(s) {
		lines = append(lines, s[start:])
	}
	return lines
}

func containsStr(s, substr string) bool {
	for i := 0; i <= len(s)-len(substr); i++ {
		if s[i:i+len(substr)] == substr {
			return true
		}
	}
	return false
}
