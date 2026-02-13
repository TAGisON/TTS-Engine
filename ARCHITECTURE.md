# TTS-Engine Architecture

## Runtime & Technology Choices

### Production Runtime: Go 1.22+

**Justification:**
- **Latency**: Sub-millisecond goroutine scheduling; no stop-the-world GC pauses with careful use of sync.Pool and arena allocation for audio buffers
- **Concurrency**: Goroutines + channels provide natural bounded-queue semantics (ring buffers via buffered channels), select-based multiplexing for simultaneous RTP + WebSocket streaming
- **FFI**: cgo provides direct C interop for ONNX Runtime, libsoxr, and codec libraries without serialization overhead
- **Ecosystem**: Mature gRPC (google.golang.org/grpc), WebSocket (gorilla/websocket → nhooyr/websocket), Prometheus client, OpenTelemetry SDK
- **Deployment**: Single static binary, minimal container image (~50MB with models)
- **Trade-off vs Rust**: Go sacrifices ~10% raw throughput for 3x faster development velocity and simpler concurrency model. For TTS where ONNX Runtime dominates CPU time, the Go overhead is negligible.

### Primary TTS Backend: Piper TTS (VITS2 architecture, ONNX Runtime)

**Justification:**
- VITS2 end-to-end architecture: text → mel → audio in single model pass
- ONNX Runtime with CPU EP (MKL-DNN/oneDNN) provides INT8 quantization support
- Pre-trained models for Hindi (hi_IN), Bengali (bn_IN), Kannada (kn_IN), Telugu (te_IN), Tamil (ta_IN)
- Phoneme-based input supports code-mixing via language-tagged phoneme sequences
- Model sizes: 15-63MB (quantized), fits in L2/L3 cache
- Inference: ~30ms for short sentence on modern CPU (4-core)

### Fallback TTS: eSpeak-ng

**Justification:**
- Formant synthesis: <5ms latency, ~2MB memory
- Supports 100+ languages including all major Indian languages
- Used as phonemizer frontend AND emergency fallback
- Quality: robotic but intelligible — acceptable for IVR fallback

### Speaker Embeddings: ECAPA-TDNN (SpeechBrain, ONNX export)

**Justification:**
- 192-dimensional speaker embeddings
- State-of-the-art speaker verification (EER < 1% on VoxCeleb)
- ONNX export available, CPU inference ~50ms for 5s clip
- Embeddings condition Piper VITS2 via speaker embedding injection

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        TTS-Engine                                │
│                                                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐    │
│  │ gRPC     │  │WebSocket │  │ REST/    │  │ CLI          │    │
│  │ Server   │  │ Server   │  │ HTTP     │  │ (voice mgmt) │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘    │
│       │              │             │               │             │
│       └──────────────┴─────────────┴───────────────┘             │
│                          │                                       │
│                  ┌───────▼────────┐                              │
│                  │  Request Router │  (JWT auth, rate limit,     │
│                  │  & Scheduler    │   correlation ID, trace)    │
│                  └───────┬────────┘                              │
│                          │                                       │
│           ┌──────────────┼──────────────┐                       │
│           │              │              │                        │
│    ┌──────▼──────┐ ┌────▼─────┐ ┌─────▼──────┐                │
│    │ Text        │ │ Voice-ID │ │ Emotion    │                │
│    │ Preprocessor│ │ Resolver │ │ Controller │                │
│    │ (NLP/G2P)   │ │          │ │            │                │
│    └──────┬──────┘ └────┬─────┘ └─────┬──────┘                │
│           │              │              │                        │
│           └──────────────┼──────────────┘                        │
│                          │                                       │
│                  ┌───────▼────────┐                              │
│                  │  TTS Inference  │  (ONNX Runtime, models     │
│                  │  Engine         │   loaded at startup)        │
│                  └───────┬────────┘                              │
│                          │                                       │
│                  ┌───────▼────────┐                              │
│                  │  Audio Pipeline │  (ring buffer, lock-free)  │
│                  │                 │                              │
│                  │  ┌───────────┐  │                             │
│                  │  │ Resampler │  │  libsoxr FFI               │
│                  │  └─────┬─────┘  │                             │
│                  │        │        │                              │
│                  │  ┌─────▼─────┐  │                             │
│                  │  │ Splitter  │  │  Fan-out to formats        │
│                  │  └──┬──┬──┬──┘  │                             │
│                  └─────┼──┼──┼─────┘                             │
│                        │  │  │                                   │
│            ┌───────────┘  │  └───────────┐                      │
│            │              │              │                        │
│     ┌──────▼──────┐ ┌────▼─────┐ ┌─────▼──────┐                │
│     │ RTP Framer  │ │ WAV      │ │ File       │                │
│     │ (PCMU 8kHz) │ │ Streamer │ │ Encoder    │                │
│     │ 20ms frames │ │ (WS/gRPC)│ │ (WAV/MP3)  │                │
│     └──────┬──────┘ └────┬─────┘ └─────┬──────┘                │
│            │              │              │                        │
│     ┌──────▼──────┐ ┌────▼─────┐ ┌─────▼──────┐                │
│     │ Jitter Comp │ │ WS/gRPC  │ │ HTTP       │                │
│     │ + RTP Send  │ │ Stream   │ │ Response   │                │
│     └─────────────┘ └──────────┘ └────────────┘                │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ Observability: Prometheus │ OpenTelemetry │ JSON Logs   │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

## Latency Budget (Short Sentence, CPU-only)

```
Component                  Target    Notes
─────────────────────────────────────────────────────
Text preprocessing/G2P      5 ms     eSpeak phonemizer
Voice-ID lookup              1 ms     In-memory map
Emotion conditioning         1 ms     Parameter injection
ONNX inference (VITS2)      30 ms     INT8 quantized, 4 threads
Audio post-processing        3 ms     Gain normalization
Resampling (if needed)       3 ms     libsoxr, VHQ mode
μ-law encoding               1 ms     Table lookup
RTP framing                  1 ms     Zero-copy slice
Buffer + scheduling          3 ms     Ring buffer dequeue
Network send                 2 ms     Kernel bypass if available
─────────────────────────────────────────────────────
TOTAL first chunk           ≤50 ms
Full short sentence        ≤150 ms    (including all chunks)
```

## Concurrency Model

```
                    ┌─────────────┐
                    │  Acceptor   │  (1 goroutine per listener)
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Worker Pool │  (N = GOMAXPROCS, configurable)
                    │             │
                    │  Request    │  Bounded channel (backpressure)
                    │  Queue      │  Default: 256 slots
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
        ┌─────▼─────┐ ┌───▼───┐ ┌─────▼─────┐
        │ Inference  │ │ Infer │ │ Inference  │
        │ Worker 1   │ │ Wk 2  │ │ Worker N   │
        └─────┬──────┘ └───┬───┘ └─────┬──────┘
              │            │            │
              └────────────┼────────────┘
                           │
                    ┌──────▼──────┐
                    │ Ring Buffer │  Lock-free SPMC
                    │ (per req)   │  4096 samples/slot
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
        ┌─────▼─────┐ ┌───▼───┐ ┌─────▼─────┐
        │ RTP Sender│ │ WS    │ │ File      │
        │ (paced)   │ │Stream │ │ Writer    │
        └───────────┘ └───────┘ └───────────┘
```

## Backpressure Policy (Configurable)

1. **bounded-reject** (default): Fixed-size channel; new requests rejected with 503 when full
2. **bounded-drop-oldest**: Drops oldest queued request
3. **unbounded-warn**: No limit but emits warning metrics at threshold

## Security Model

- TLS 1.3 for all external endpoints (gRPC, WebSocket, REST)
- JWT (RS256) authentication with configurable issuer/audience
- Embeddings encrypted at rest (AES-256-GCM)
- No PII/audio in logs (hash-based correlation IDs only)
- Consent flow with documented deletion API

## Indian Language Support

| Language | Piper Model | eSpeak Code | Script |
|----------|------------|-------------|--------|
| Hindi | hi_IN-swara | hi | Devanagari |
| Bengali | bn_IN | bn | Bengali |
| Tamil | ta_IN | ta | Tamil |
| Telugu | te_IN | te | Telugu |
| Kannada | kn_IN | kn | Kannada |
| Marathi | mr_IN | mr | Devanagari |
| Gujarati | gu_IN | gu | Gujarati |
| English (IN) | en_IN | en-in | Latin |
| Panjabi 

### Code-Mixing Strategy
1. Language detection per word/phrase (fasttext-based, offline)
2. Per-segment phonemization with language-appropriate G2P
3. Phoneme sequence concatenation with prosody smoothing
4. Single VITS2 pass with language embedding tokens
