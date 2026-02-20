# TTS-Engine v2 Architecture

## Overview

TTS-Engine v2 is an **Indian Multilingual Text-to-Speech platform** supporting **17 languages** across **4 synthesis backends**, designed for CPU-first deployment with quality-over-speed philosophy. The system operates fully offline with zero internet dependency.

## Runtime & Technology Choices

### Production Runtime: Go 1.22+

- **Latency**: Sub-millisecond goroutine scheduling; careful `sync.Pool` usage for audio buffers
- **Concurrency**: Goroutines + channels provide bounded-queue semantics, select-based multiplexing for simultaneous RTP + WebSocket streaming
- **FFI**: cgo for ONNX Runtime, libsoxr; Python subprocess management for AI4Bharat and MMS-TTS backends
- **Ecosystem**: gRPC, WebSocket (nhooyr/websocket), Prometheus, OpenTelemetry
- **Deployment**: Single static binary + Python sidecar processes, ~200MB container with all models

### Backend 1: Piper TTS (VITS2, ONNX Runtime) — 7 Languages

- VITS2 end-to-end: text → mel → audio in single model pass
- ONNX Runtime CPU EP with INT8 quantization (MKL-DNN/oneDNN)
- Languages: en_US, en_GB, en_IN, hi_IN, te_IN, ml_IN, ne_NP
- Model sizes: 15-63MB, inference ~30ms on 4-core CPU
- Executed as piper subprocess with stdin/stdout pipe

### Backend 2: AI4Bharat (FastPitch + HiFi-GAN) — 7 Languages

- Two-stage pipeline: FastPitch spectrogram → HiFi-GAN vocoder
- Languages: mr_IN, bn_IN, gu_IN, ta_IN, kn_IN, as_IN, or_IN
- Python subprocess via `scripts/tts_synthesize.py`
- Model type: IndicTTS with native script support
- Inference ~200ms, sample rate 22050Hz

### Backend 3: MMS-TTS (Meta Multilingual, VITS) — 3 Languages

- Meta's Massively Multilingual Speech project, VITS architecture
- Languages: pa_IN (Punjabi), ur_PK (Urdu), sa_IN (Sanskrit)
- Python subprocess via `scripts/tts_mms_synthesize.py`
- HuggingFace transformers, sample rate 16000Hz
- Inference ~300ms, covers underrepresented languages

### Backend 4: eSpeak-ng (Formant Fallback) — All 17 Languages

- Formant synthesis: <5ms latency, ~2MB memory
- Emergency fallback for all languages
- Also serves as phonemizer frontend for G2P
- Quality: robotic but intelligible — acceptable for IVR fallback

### Speaker Embeddings: ECAPA-TDNN (SpeechBrain, ONNX)

- 192-dimensional speaker embeddings for voice cloning
- CPU inference ~50ms for 5s clip
- Embeddings condition Piper VITS2 via speaker embedding injection

## High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                       TTS-Engine v2                                   │
│                  Indian Multilingual Platform                         │
│                                                                       │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────┐  │
│  │ gRPC     │  │WebSocket │  │ REST/    │  │ Web UI   │  │ CLI  │  │
│  │ :50051   │  │ :8080    │  │ HTTP     │  │ (SPA)   │  │voiceC│  │
│  │          │  │          │  │ :8081    │  │          │  │ tl   │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──┬───┘  │
│       └──────────────┴─────────────┴─────────────┴────────────┘      │
│                                  │                                    │
│                   ┌──────────────▼──────────────┐                    │
│                   │     Request Router           │                    │
│                   │  JWT auth · rate limit ·     │                    │
│                   │  correlation ID · tracing    │                    │
│                   └──────────────┬──────────────┘                    │
│                                  │                                    │
│              ┌───────────────────┼───────────────────┐               │
│              │                   │                   │                │
│     ┌────────▼────────┐ ┌───────▼───────┐ ┌────────▼────────┐      │
│     │ Transliterator  │ │ Language      │ │ Voice-ID        │      │
│     │ (Romanized→     │ │ Router        │ │ Resolver        │      │
│     │  Native Script) │ │ (Auto-select  │ │ (Custom/Base)   │      │
│     └────────┬────────┘ │  backend)     │ └────────┬────────┘      │
│              │          └───────┬───────┘          │                │
│              └──────────────────┼──────────────────┘                │
│                                 │                                    │
│          ┌──────────────────────┼──────────────────────┐            │
│          │                      │                      │             │
│   ┌──────▼──────┐  ┌───────────▼──────────┐  ┌───────▼────────┐   │
│   │   Piper     │  │   Python Subprocess  │  │   eSpeak-ng    │   │
│   │  (ONNX)     │  │   Manager            │  │   (Fallback)   │   │
│   │             │  │                      │  │                │   │
│   │ en,hi,te,  │  │ ┌─────────────────┐  │  │  17 languages  │   │
│   │ ml,ne      │  │ │  AI4Bharat      │  │  │  <5ms latency  │   │
│   │ ~30ms      │  │ │  mr,bn,gu,ta,   │  │  └───────┬────────┘   │
│   │            │  │ │  kn,as,or       │  │          │             │
│   └──────┬─────┘  │ └─────────────────┘  │          │             │
│          │        │ ┌─────────────────┐  │          │             │
│          │        │ │  MMS-TTS        │  │          │             │
│          │        │ │  pa,ur,sa       │  │          │             │
│          │        │ └─────────────────┘  │          │             │
│          │        └───────────┬──────────┘          │             │
│          └────────────────────┼──────────────────────┘             │
│                               │                                    │
│                    ┌──────────▼──────────┐                         │
│                    │   Audio Pipeline     │                         │
│                    │                      │                         │
│                    │  Pace Control ────── │  0.25x – 4.0x          │
│                    │  Resampler ───────── │  libsoxr HQ            │
│                    │  Ring Buffer ─────── │  Lock-free SPMC         │
│                    │  Splitter ─────────  │  Fan-out to formats     │
│                    └──────────┬──────────┘                         │
│                               │                                    │
│              ┌────────────────┼────────────────┐                   │
│              │                │                │                    │
│       ┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐            │
│       │ RTP Framer  │ │ WAV/WS     │ │ File        │            │
│       │ PCMU 8kHz   │ │ Streamer   │ │ Encoder     │            │
│       │ 20ms frames │ │            │ │ (WAV/MP3)   │            │
│       └─────────────┘ └────────────┘ └─────────────┘            │
│                                                                    │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │  Model Manager: Download · Cache (LRU) · Load/Unload      │   │
│  └────────────────────────────────────────────────────────────┘   │
│                                                                    │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │  Training Pipeline: Piper + Coqui dual-backend training    │   │
│  │  SSE progress · Quality scoring · INT8 quantization        │   │
│  └────────────────────────────────────────────────────────────┘   │
│                                                                    │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │  Observability: Prometheus · OpenTelemetry · JSON Logs     │   │
│  └────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
```

## Language Router

The Language Router automatically selects the optimal backend for each request:

```
Input: { text, language, backend? }
  │
  ├─ If backend specified → use that backend
  │
  ├─ If language in Piper set → Piper (fastest, highest quality for supported langs)
  │
  ├─ If language in AI4Bharat set → AI4Bharat (native Indic quality)
  │
  ├─ If language in MMS-TTS set → MMS-TTS (underrepresented languages)
  │
  └─ Fallback → eSpeak-ng (always available)
```

## Latency Budget (Short Sentence, CPU-only)

| Component | Piper | AI4Bharat | MMS-TTS | eSpeak |
|-----------|-------|-----------|---------|--------|
| Text preprocessing/G2P | 5ms | 10ms | 10ms | 2ms |
| Transliteration | 2ms | 2ms | 2ms | 2ms |
| Language routing | 1ms | 1ms | 1ms | 1ms |
| Model inference | 30ms | 200ms | 300ms | 3ms |
| Audio post-processing | 3ms | 3ms | 3ms | 1ms |
| Resampling | 3ms | 3ms | 5ms | 3ms |
| Pace adjustment | 2ms | 2ms | 2ms | 1ms |
| Buffer + scheduling | 3ms | 3ms | 3ms | 2ms |
| **TOTAL first chunk** | **≤50ms** | **≤225ms** | **≤325ms** | **≤15ms** |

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
        │ (Piper/    │ │       │ │            │
        │  Python)   │ │       │ │            │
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

## Python Subprocess Management

AI4Bharat and MMS-TTS backends run as managed Python subprocesses:

1. **Startup**: Go spawns Python process with stdin/stdout JSON protocol
2. **Request**: Go writes JSON request to subprocess stdin
3. **Response**: Python writes JSON response (with base64 audio) to stdout
4. **Health**: Periodic keepalive pings, auto-restart on crash
5. **Resource**: Each subprocess limited by `ulimit` and Go-side timeout
6. **Pooling**: Configurable pool size per backend (default: 1 each)

## Training Pipeline

Dual-backend voice training with SSE progress streaming:

```
Upload Audio → Preprocess → Select Backend → Train → Evaluate → Export
                                │
                     ┌──────────┼──────────┐
                     │                     │
              ┌──────▼──────┐    ┌─────────▼─────────┐
              │ Piper Train │    │ Coqui TTS Train   │
              │ VITS2 fine- │    │ XTTS/VITS fine-   │
              │ tune        │    │ tune               │
              └──────┬──────┘    └─────────┬─────────┘
                     │                     │
                     └──────────┬──────────┘
                                │
                     ┌──────────▼──────────┐
                     │ Quality Evaluation   │
                     │ MOS + Similarity     │
                     │ + INT8 Quantization  │
                     └─────────────────────┘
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

## Indian Language Support — 17 Languages, 4 Backends

| Language | Code | Backend | Script | Model |
|----------|------|---------|--------|-------|
| English (US) | en_US | Piper | Latin | en_US-lessac-medium |
| English (UK) | en_GB | Piper | Latin | en_GB-alba-medium |
| English (IN) | en_IN | Piper | Latin | en_IN-english-medium |
| Hindi | hi_IN | Piper | Devanagari | hi_IN-pratham-medium |
| Telugu | te_IN | Piper | Telugu | te_IN-telugu-medium |
| Malayalam | ml_IN | Piper | Malayalam | ml_IN-malayalam-medium |
| Nepali | ne_NP | Piper | Devanagari | ne_NP-nepali-medium |
| Marathi | mr_IN | AI4Bharat | Devanagari | IndicTTS |
| Bengali | bn_IN | AI4Bharat | Bengali | IndicTTS |
| Gujarati | gu_IN | AI4Bharat | Gujarati | IndicTTS |
| Tamil | ta_IN | AI4Bharat | Tamil | IndicTTS |
| Kannada | kn_IN | AI4Bharat | Kannada | IndicTTS |
| Assamese | as_IN | AI4Bharat | Bengali | IndicTTS |
| Odia | or_IN | AI4Bharat | Odia | IndicTTS |
| Punjabi | pa_IN | MMS-TTS | Gurmukhi | facebook/mms-tts |
| Urdu | ur_PK | MMS-TTS | Arabic | facebook/mms-tts |
| Sanskrit | sa_IN | MMS-TTS | Devanagari | facebook/mms-tts |

### Code-Mixing Strategy

1. Language detection per word/phrase (fasttext-based, offline)
2. Per-segment phonemization with language-appropriate G2P
3. Phoneme sequence concatenation with prosody smoothing
4. Single VITS2 pass with language embedding tokens

## Key Design Decisions

1. **CPU-first**: No GPU dependency. All models optimized for CPU inference with INT8 quantization.
2. **Quality over speed**: AI4Bharat at 200ms beats eSpeak at 5ms for natural-sounding Indic languages.
3. **Auto backend selection**: Language router picks optimal backend per request — no user configuration needed.
4. **Transliteration**: Romanized input auto-converted to native script before synthesis.
5. **Model caching**: LRU cache with configurable max models, preload for hot languages.
6. **Single binary + Python sidecar**: Go handles routing/streaming/API, Python handles ML inference for Indic backends.

## API Surface

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/synthesize` | POST | Text-to-speech synthesis (all backends) |
| `/v1/convertAndSend/` | POST | Trigger WS-streamed synthesis |
| `/v1/voices` | GET | List available voices |
| `/v1/voices/custom/upload` | POST | Upload custom voice audio |
| `/v1/languages` | GET | List supported languages with backends |
| `/v1/transliterate` | POST | Transliterate text between scripts |
| `/v1/models` | GET | List installed models |
| `/v1/models/{id}` | GET | Model details |
| `/v1/models/{id}/download` | POST | Download new model |
| `/v1/backends` | GET | Backend status and availability |
| `/v1/device` | GET | Device/hardware information |
| `/v1/pace/presets` | GET | Available pace presets |
| `/v1/training/start` | POST | Start voice training job |
| `/v1/training/stream` | GET (SSE) | Stream training progress |
| `/v1/training/jobs` | GET | List training jobs |
| `/v1/training/cancel` | POST | Cancel training job |
| `/v1/status` | GET | Server health and status |
| `/ws/tts` | WebSocket | Real-time streaming TTS |
| `/ws/testcall` | WebSocket | Test call simulation |
