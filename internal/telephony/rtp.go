// Package telephony implements RTP framing, PCMU encoding, jitter compensation,
// and pacing scheduler for telephony output.
package telephony

import (
	"encoding/binary"
	"math/rand"
	"net"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tts-engine/tts-engine/internal/audio"
	"github.com/tts-engine/tts-engine/internal/logging"
)

const (
	// RTP header constants
	rtpVersion    = 2
	rtpHeaderSize = 12

	// PCMU constants
	pcmuPayloadType = 0
	pcmuClockRate   = 8000
	pcmuFrameMs     = 20
	pcmuFrameSize   = 160 // 8000 * 20/1000 = 160 samples per frame

	// Jitter compensation
	defaultJitterBufMs = 20
	maxJitterMs        = 10
)

// RTPFramer creates RTP packets from audio data.
type RTPFramer struct {
	ssrc        uint32
	seqNum      uint16
	timestamp   uint32
	payloadType uint8
	mu          sync.Mutex
}

// RTPPacket represents a complete RTP packet.
type RTPPacket struct {
	Header  RTPHeader
	Payload []byte
	Raw     []byte // complete serialized packet
}

// RTPHeader is the fixed 12-byte RTP header.
type RTPHeader struct {
	Version     uint8
	Padding     bool
	Extension   bool
	CSRCCount   uint8
	Marker      bool
	PayloadType uint8
	SeqNum      uint16
	Timestamp   uint32
	SSRC        uint32
}

// NewRTPFramer creates a new RTP framer with the given SSRC.
func NewRTPFramer(ssrc uint32) *RTPFramer {
	if ssrc == 0 {
		ssrc = rand.Uint32()
	}
	return &RTPFramer{
		ssrc:        ssrc,
		seqNum:      uint16(rand.Intn(65536)),
		timestamp:   rand.Uint32(),
		payloadType: pcmuPayloadType,
	}
}

// Frame creates an RTP packet from PCMU payload data.
// Thread-safe via mutex (called infrequently relative to audio processing).
func (f *RTPFramer) Frame(pcmuData []byte, marker bool) *RTPPacket {
	f.mu.Lock()
	defer f.mu.Unlock()

	header := RTPHeader{
		Version:     rtpVersion,
		PayloadType: f.payloadType,
		SeqNum:      f.seqNum,
		Timestamp:   f.timestamp,
		SSRC:        f.ssrc,
		Marker:      marker,
	}

	// Serialize header + payload
	raw := make([]byte, rtpHeaderSize+len(pcmuData))
	raw[0] = (rtpVersion << 6) // V=2, P=0, X=0, CC=0
	if marker {
		raw[1] = 0x80 | f.payloadType // M=1
	} else {
		raw[1] = f.payloadType // M=0
	}
	binary.BigEndian.PutUint16(raw[2:4], f.seqNum)
	binary.BigEndian.PutUint32(raw[4:8], f.timestamp)
	binary.BigEndian.PutUint32(raw[8:12], f.ssrc)
	copy(raw[rtpHeaderSize:], pcmuData)

	f.seqNum++
	f.timestamp += pcmuFrameSize // advance by frame size in samples

	return &RTPPacket{
		Header:  header,
		Payload: pcmuData,
		Raw:     raw,
	}
}

// FrameAudio takes float32 audio at any sample rate, resamples to 8kHz,
// encodes to μ-law, and creates 20ms RTP frames.
func (f *RTPFramer) FrameAudio(samples []float32, sampleRate int) []*RTPPacket {
	// Resample to 8kHz if needed
	if sampleRate != pcmuClockRate {
		resampler := audio.NewResampler(sampleRate, pcmuClockRate, audio.QualityHigh)
		samples = resampler.Process(samples)
		defer resampler.Close()
	}

	// Convert to int16 for μ-law encoding
	pcm16 := make([]int16, len(samples))
	audio.Float32ToInt16(samples, pcm16)

	// Frame into 20ms (160 sample) chunks
	var packets []*RTPPacket
	for offset := 0; offset+pcmuFrameSize <= len(pcm16); offset += pcmuFrameSize {
		frame := pcm16[offset : offset+pcmuFrameSize]
		mulaw := make([]byte, pcmuFrameSize)
		audio.EncodeMuLaw(frame, mulaw)

		marker := offset == 0 // first packet gets marker bit
		pkt := f.Frame(mulaw, marker)
		packets = append(packets, pkt)
	}

	return packets
}

// PacingSender sends RTP packets at precise 20ms intervals with jitter compensation.
type PacingSender struct {
	conn       *net.UDPConn
	targetAddr *net.UDPAddr
	framer     *RTPFramer
	logger     *logging.Logger

	// Jitter compensation
	jitterBufMs int
	sendCount   atomic.Int64
	jitterStats JitterStats

	// Control
	stopCh chan struct{}
	wg     sync.WaitGroup
}

// JitterStats tracks RTP send timing statistics.
type JitterStats struct {
	mu          sync.Mutex
	samples     []time.Duration
	maxSamples  int
	totalJitter time.Duration
	maxJitter   time.Duration
	packetsSent int64
}

// NewPacingSender creates a new RTP sender with jitter compensation.
func NewPacingSender(targetAddr string, framer *RTPFramer, logger *logging.Logger) (*PacingSender, error) {
	addr, err := net.ResolveUDPAddr("udp", targetAddr)
	if err != nil {
		return nil, err
	}

	conn, err := net.DialUDP("udp", nil, addr)
	if err != nil {
		return nil, err
	}

	return &PacingSender{
		conn:        conn,
		targetAddr:  addr,
		framer:      framer,
		logger:      logger.WithComponent("rtp-sender"),
		jitterBufMs: defaultJitterBufMs,
		jitterStats: JitterStats{maxSamples: 1000},
		stopCh:      make(chan struct{}),
	}, nil
}

// SendPackets sends a stream of RTP packets with precise 20ms pacing.
// Uses high-resolution timer and busy-wait for sub-ms accuracy.
func (ps *PacingSender) SendPackets(packets []*RTPPacket) error {
	if len(packets) == 0 {
		return nil
	}

	interval := time.Duration(pcmuFrameMs) * time.Millisecond
	nextSend := time.Now()

	for i, pkt := range packets {
		select {
		case <-ps.stopCh:
			return nil
		default:
		}

		// Wait until next send time with high-precision pacing
		now := time.Now()
		if now.Before(nextSend) {
			sleepDur := nextSend.Sub(now)
			if sleepDur > time.Millisecond {
				// Sleep for bulk of duration
				time.Sleep(sleepDur - 500*time.Microsecond)
			}
			// Busy-wait for final precision
			for time.Now().Before(nextSend) {
				// spin
			}
		}

		sendTime := time.Now()

		// Send packet
		_, err := ps.conn.Write(pkt.Raw)
		if err != nil {
			ps.logger.Warn("RTP send error", "error", err, "seq", pkt.Header.SeqNum)
			continue
		}

		// Track jitter
		if i > 0 {
			jitter := sendTime.Sub(nextSend)
			if jitter < 0 {
				jitter = -jitter
			}
			ps.jitterStats.record(jitter)
		}

		ps.sendCount.Add(1)
		nextSend = nextSend.Add(interval)
	}

	return nil
}

// Stats returns current jitter statistics.
func (ps *PacingSender) Stats() (p50, p95, p99 time.Duration, maxJitter time.Duration) {
	return ps.jitterStats.percentiles()
}

// Close stops the sender and releases resources.
func (ps *PacingSender) Close() error {
	close(ps.stopCh)
	ps.wg.Wait()
	return ps.conn.Close()
}

func (js *JitterStats) record(jitter time.Duration) {
	js.mu.Lock()
	defer js.mu.Unlock()

	js.packetsSent++
	js.totalJitter += jitter
	if jitter > js.maxJitter {
		js.maxJitter = jitter
	}

	if len(js.samples) < js.maxSamples {
		js.samples = append(js.samples, jitter)
	} else {
		// Circular overwrite
		idx := int(js.packetsSent) % js.maxSamples
		js.samples[idx] = jitter
	}
}

func (js *JitterStats) percentiles() (p50, p95, p99, max time.Duration) {
	js.mu.Lock()
	defer js.mu.Unlock()

	if len(js.samples) == 0 {
		return 0, 0, 0, 0
	}

	// Sort samples for percentile calculation
	sorted := make([]time.Duration, len(js.samples))
	copy(sorted, js.samples)
	sortDurations(sorted)

	n := len(sorted)
	p50 = sorted[n*50/100]
	p95 = sorted[n*95/100]
	if n > 1 {
		p99 = sorted[n*99/100]
	} else {
		p99 = sorted[n-1]
	}

	return p50, p95, p99, js.maxJitter
}

func sortDurations(d []time.Duration) {
	// Simple insertion sort (small arrays)
	for i := 1; i < len(d); i++ {
		key := d[i]
		j := i - 1
		for j >= 0 && d[j] > key {
			d[j+1] = d[j]
			j--
		}
		d[j+1] = key
	}
}

// GenerateSDP produces an SDP description for the RTP stream.
func GenerateSDP(targetAddr string, ssrc uint32) string {
	return "v=0\r\n" +
		"o=tts-engine 0 0 IN IP4 0.0.0.0\r\n" +
		"s=TTS Audio Stream\r\n" +
		"c=IN IP4 " + targetAddr + "\r\n" +
		"t=0 0\r\n" +
		"m=audio 5004 RTP/AVP 0\r\n" +
		"a=rtpmap:0 PCMU/8000\r\n" +
		"a=ptime:20\r\n" +
		"a=sendonly\r\n"
}
