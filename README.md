# TTS-Engine v2

A production-ready, CPU-first **Indian Multilingual Text-to-Speech platform** built in Go. Supports **17 languages** across **4 synthesis backends** (Piper, AI4Bharat, MMS-TTS, eSpeak-ng) with voice cloning, real-time streaming, model management, and a built-in web UI.

## Features

- **17 Indian Languages** — Hindi, Bengali, Tamil, Telugu, Kannada, Marathi, Gujarati, Malayalam, Nepali, Assamese, Odia, Punjabi, Urdu, Sanskrit + English (US/UK/IN)
- **4 TTS Backends** — Piper (VITS2/ONNX), AI4Bharat (FastPitch+HiFi-GAN), MMS-TTS (Meta VITS), eSpeak-ng (fallback)
- **CPU-first design** — Scales from laptop (2-core) to server (32-core) without GPU
- **Auto backend selection** — Language router picks the best backend per request
- **Transliteration** — Romanized input auto-converted to native script
- **Pace control** — 0.25x to 4.0x speed adjustment with presets
- **Voice cloning** — 30-120s enrollment via ECAPA-TDNN speaker embeddings
- **Voice training** — Dual-backend training (Piper + Coqui) with SSE progress streaming
- **Model manager** — Download, cache (LRU), load/unload models at runtime
- **Multi-format streaming** — RTP/PCMU 8kHz + WAV/PCM WebSocket/gRPC + file output
- **Low latency** — First audio chunk ≤50ms (Piper), ≤225ms (AI4Bharat)
- **Web UI** — Full-featured dark-theme SPA for synthesis, training, model management
- **Quality scoring** — Automated MOS estimation and voice similarity metrics

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        TTS-Engine v2                          │
│              Indian Multilingual Platform                     │
├──────────────────────────────────────────────────────────────┤
│  gRPC :50051  │  WebSocket :8080  │  REST :8081  │  Web UI  │
├──────────────────────────────────────────────────────────────┤
│              Transliterator · Language Router                 │
├──────────┬──────────────────┬────────────────────┬───────────┤
│  Piper   │  AI4Bharat       │  MMS-TTS           │  eSpeak   │
│  VITS2   │  FastPitch+      │  Meta VITS         │  Formant  │
│  ONNX    │  HiFi-GAN        │  HuggingFace       │  Fallback │
│  7 langs │  7 langs         │  3 langs           │  17 langs │
│  ~30ms   │  ~200ms          │  ~300ms            │  ~5ms     │
├──────────┴──────────────────┴────────────────────┴───────────┤
│  Audio Pipeline: Pace → Resample → Ring Buffer → Splitter    │
├──────────────────────────────────────────────────────────────┤
│  Model Manager │ Training Pipeline │ Voice Embeddings         │
├──────────────────────────────────────────────────────────────┤
│  Prometheus │ OpenTelemetry │ JSON Logs │ Grafana Dashboards  │
└──────────────────────────────────────────────────────────────┘
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed design decisions.

## Language Support

| Language | Code | Backend | Script |
|----------|------|---------|--------|
| English (US) | en_US | Piper | Latin |
| English (UK) | en_GB | Piper | Latin |
| English (IN) | en_IN | Piper | Latin |
| Hindi | hi_IN | Piper | Devanagari |
| Telugu | te_IN | Piper | Telugu |
| Malayalam | ml_IN | Piper | Malayalam |
| Nepali | ne_NP | Piper | Devanagari |
| Marathi | mr_IN | AI4Bharat | Devanagari |
| Bengali | bn_IN | AI4Bharat | Bengali |
| Gujarati | gu_IN | AI4Bharat | Gujarati |
| Tamil | ta_IN | AI4Bharat | Tamil |
| Kannada | kn_IN | AI4Bharat | Kannada |
| Assamese | as_IN | AI4Bharat | Bengali |
| Odia | or_IN | AI4Bharat | Odia |
| Punjabi | pa_IN | MMS-TTS | Gurmukhi |
| Urdu | ur_PK | MMS-TTS | Arabic |
| Sanskrit | sa_IN | MMS-TTS | Devanagari |

## Quick Start

### Prerequisites

- Go 1.22+
- Python 3.9+ (for AI4Bharat/MMS-TTS backends)
- Docker & Docker Compose (for full stack)
- Piper TTS binary + models

### Build & Run

```bash
# Build all binaries
make build

# Run locally
make run

# Or with Docker Compose (includes Prometheus + Grafana)
make docker-run
```

### Install Python Dependencies

```bash
pip install -r scripts/requirements.txt
```

### CLI — Voice Management

```bash
# Build the CLI
make voicectl

# Enroll a new voice (requires consent)
./bin/voicectl ingest --name "speaker1" --audio recording.wav

# List enrolled voices
./bin/voicectl list

# Calibrate quality
./bin/voicectl calibrate --voice-id <id>
```

## API Usage

### REST — Synthesize (auto-backend selection)

```bash
curl -X POST http://localhost:8081/v1/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "नमस्ते, यह एक test है",
    "language": "hi_IN",
    "output_format": "wav",
    "speed": 1.0,
    "transliterate": true
  }' --output output.wav
```

### REST — List Languages

```bash
curl http://localhost:8081/v1/languages
```

### REST — Transliterate

```bash
curl -X POST http://localhost:8081/v1/transliterate \
  -H "Content-Type: application/json" \
  -d '{"text": "namaste", "source": "romanized", "target": "hi_IN"}'
```

### REST — Model Management

```bash
# List installed models
curl http://localhost:8081/v1/models

# Download a model
curl -X POST http://localhost:8081/v1/models/hi_IN-pratham-medium/download

# Check backend status
curl http://localhost:8081/v1/backends
```

### WebSocket — Streaming TTS

```json
{
  "type": "synthesize",
  "request_id": "req-001",
  "text": "Hello, यह code-mixed text है",
  "language": "hi_IN",
  "voice_id": "default",
  "speed": 1.0,
  "rtp": {
    "enabled": true,
    "destination": "192.168.1.100:5004"
  }
}
```

### Start Voice Training

```bash
curl -X POST http://localhost:8081/v1/training/start \
  -H "Content-Type: application/json" \
  -d '{
    "voice_id": "my-voice",
    "voice_name": "My Voice",
    "audio_path": "data/voice_uploads/my-voice.wav",
    "language": "hi_IN",
    "training_backend": "auto",
    "epochs": 500,
    "quality_target": 90
  }'
```

## Configuration

Edit `config.yaml`:

| Setting | Default | Description |
|---------|---------|-------------|
| `server.http_addr` | `:8081` | REST API address |
| `server.websocket_addr` | `:8080` | WebSocket address |
| `server.grpc_addr` | `:50051` | gRPC address |
| `tts.primary_backend` | `piper` | Primary TTS backend |
| `tts.fallback_backend` | `espeak` | Fallback backend |
| `tts.model_dir` | `./models` | Model directory |
| `multilingual.enabled` | `true` | Enable multi-backend routing |
| `multilingual.auto_backend_selection` | `true` | Auto-select backend per language |
| `multilingual.transliteration.enabled` | `true` | Enable transliteration |
| `multilingual.pace.default` | `1.0` | Default speech pace |
| `training.enabled` | `true` | Enable voice training |
| `training.default_backend` | `auto` | Training backend (auto/piper/coqui) |
| `resources.profile` | `laptop` | Resource profile |
| `resources.model_cache.max_models` | `10` | Max cached models |

See [config.yaml](config.yaml) for full reference.

## Resource Profiles

| Profile | Workers | Queue | Memory | Use Case |
|---------|---------|-------|--------|----------|
| `laptop` | 2 | 64 | 2GB | Development |
| `workstation` | 4 | 128 | 4GB | Testing |
| `server` | 8 | 256 | 8GB | Production |

## Observability

- **Metrics**: Prometheus at `:9090/metrics`
- **Dashboards**: Grafana at `:3000` (auto-provisioned)
- **Logging**: Structured JSON via zap with request logging
- **Alerts**: CPU, memory, latency p95/p99, queue size, error rate, backend failures

## Testing

```bash
make test          # Unit tests with race detection
make coverage      # Coverage report (threshold: 60%)
make bench         # Performance benchmarks
make e2e           # End-to-end tests
make perf          # Load test harness (4 callers, 30s)
```

## Project Structure

```
├── cmd/
│   ├── server/        # Server entry point
│   ├── train/         # Training CLI entry point
│   └── voicectl/      # Voice management CLI
├── internal/
│   ├── audio/         # DSP: resampler, ring buffer
│   ├── config/        # Configuration loading & validation
│   ├── embeddings/    # ECAPA-TDNN voice enrollment & store
│   ├── logging/       # Structured logging (zap)
│   ├── metrics/       # Prometheus metrics
│   ├── pool/          # Buffer pool management
│   ├── server/        # HTTP/WS/gRPC server, route handlers
│   ├── telephony/     # RTP framer & pacing sender
│   ├── training/      # Training pipeline (Piper + Coqui)
│   └── tts/           # TTS engine, multi-backend, voice profiles
├── scripts/
│   ├── tts_synthesize.py      # AI4Bharat synthesis script
│   ├── tts_mms_synthesize.py  # MMS-TTS synthesis script
│   ├── eval_quality.py        # Quality evaluation
│   └── training/              # Training scripts (Piper + Coqui)
├── web/
│   └── index.html     # Full-featured web UI
├── models/
│   ├── voices/        # Piper ONNX voice models
│   └── custom/        # Custom trained voice models
├── data/
│   ├── checkpoints/   # Training checkpoints
│   ├── embeddings/    # Voice embeddings store
│   ├── training_datasets/  # Training data
│   ├── training_jobs/      # Job state files
│   └── voice_profiles/     # Voice profile JSON
├── api/
│   ├── proto/         # Protobuf definitions
│   ├── schemas/       # JSON Schema (WebSocket)
│   └── openapi/       # OpenAPI 3.0 spec
├── infra/
│   ├── k8s/           # Kubernetes manifests
│   ├── prometheus/    # Prometheus config & alerts
│   └── grafana/       # Dashboards & provisioning
├── tests/e2e/         # End-to-end tests
├── tools/perfharness/ # Performance test harness
├── docs/              # Documentation
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── config.yaml
```

## Documentation

- [Architecture Decisions](ARCHITECTURE.md)
- [Operations Runbook](docs/runbook.md)
- [Voice Onboarding Guide](docs/voice-onboarding.md)
- [Consent & Deletion Flows](docs/consent-deletion.md)
- [Design Tradeoffs](docs/tradeoffs.md)
- [Quality Evaluation](docs/quality-evaluation.md)
- [Changelog](CHANGELOG.md)

## License

MIT
