# TTS-Engine

A production-ready, CPU-first Text-to-Speech microservice stack built in Go. Designed for Indian multilingual + code-mixed input with few-shot custom voices, simultaneous multi-format streaming (RTP PCMU, WAV/PCM, file), and sub-50ms first-chunk latency.

## Features

- **CPU-first design** — scales from laptop (2-core) to server (32-core) without GPU
- **Indian multilingual** — Hindi, Bengali, Tamil, Telugu, Kannada, code-mixed (Hinglish)
- **Few-shot voice cloning** — 30-120s enrollment via ECAPA-TDNN speaker embeddings
- **Simultaneous streaming** — RTP/PCMU 8kHz + WAV/PCM WebSocket/gRPC + file output
- **Low latency** — first audio chunk ≤50ms, full short sentence ≤150ms, jitter ≤10ms
- **No Python on hot path** — pure Go runtime with ONNX Runtime via cgo FFI

## Architecture

```
┌──────────────────────────────────────────────────┐
│                    Clients                        │
│  SIP/RTP │ WebSocket │ gRPC │ REST │ CLI          │
└─────┬────┴─────┬─────┴───┬──┴───┬──┴──┬──────────┘
      │          │         │      │     │
┌─────▼──────────▼─────────▼──────▼─────▼──────────┐
│              Go Multiplexed Server                │
│   HTTP :8080 │ WS :8081 │ gRPC :50051            │
├──────────────────────────────────────────────────┤
│              TTS Engine (Worker Pool)             │
│  Piper VITS2/ONNX │ eSpeak-ng fallback           │
├──────────────────────────────────────────────────┤
│              Audio Pipeline                       │
│  Resample → μ-law → Ring Buffer → RTP Framer     │
├──────────────────────────────────────────────────┤
│              Voice Embeddings                     │
│  ECAPA-TDNN (192-dim) │ AES-256-GCM encrypted    │
└──────────────────────────────────────────────────┘
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed design decisions.

## Quick Start

### Prerequisites

- Go 1.22+
- Docker & Docker Compose (for full stack)
- Piper TTS models (download separately)

### Build & Run

```bash
# Build
make build

# Run locally
make run

# Or with Docker Compose (includes Prometheus + Grafana)
make docker-run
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

### API Usage

**REST — Synthesize to WAV:**
```bash
curl -X POST http://localhost:8080/v1/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "नमस्ते, यह एक test है", "language": "hi", "voice_id": "default"}' \
  --output output.wav
```

**WebSocket — Streaming with RTP fan-out:**
```json
{
  "type": "synthesize",
  "request_id": "req-001",
  "text": "Hello, यह code-mixed text है",
  "language": "hi-en",
  "voice_id": "speaker1",
  "rtp": {
    "enabled": true,
    "destination": "192.168.1.100:5004"
  }
}
```

## Configuration

Edit `config.yaml` or set environment variables:

| Setting | Default | Description |
|---------|---------|-------------|
| `server.http_port` | 8080 | REST API port |
| `server.ws_port` | 8081 | WebSocket port |
| `server.grpc_port` | 50051 | gRPC port |
| `server.max_concurrent` | 2 | Worker pool size |
| `tts.model_dir` | `./models` | Piper model directory |
| `audio.output_sample_rate` | 8000 | Output sample rate (Hz) |
| `resources.profile` | `laptop` | `laptop` / `workstation` / `server` |

See [config.yaml](config.yaml) for full configuration reference.

## Resource Profiles

| Profile | Workers | Queue | Memory | Use Case |
|---------|---------|-------|--------|----------|
| `laptop` | 2 | 64 | 512MB | Development |
| `workstation` | 4 | 128 | 1024MB | Testing |
| `server` | 8 | 256 | 2048MB | Production |

## Latency Budget

| Stage | Target | Description |
|-------|--------|-------------|
| Text preprocessing | 5ms | Normalization, language detection |
| Voice-ID lookup | 1ms | In-memory cache hit |
| ONNX inference | 30ms | Piper VITS2 INT8 quantized |
| Post-processing | 3ms | Prosody, emotion overlay |
| Resample | 3ms | 22050→8000 Hz sinc/linear |
| μ-law encode | 1ms | Table-based, zero-alloc |
| RTP frame | 1ms | Header + packetize |
| Buffer | 3ms | Ring buffer write |
| Network | 2ms | UDP send |
| **Total** | **≤50ms** | **First audio chunk** |

## Observability

- **Metrics**: Prometheus at `:9090/metrics`
- **Dashboards**: Grafana at `:3000` (auto-provisioned)
- **Logging**: Structured JSON via zap
- **Alerts**: CPU, memory, latency p95/p99, queue size, error rate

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
│   └── voicectl/      # Voice management CLI
├── internal/
│   ├── audio/         # DSP: μ-law, resampler, ring buffer
│   ├── config/        # Configuration loading & validation
│   ├── embeddings/    # ECAPA-TDNN voice enrollment & store
│   ├── logging/       # Structured logging (zap)
│   ├── metrics/       # Prometheus metrics
│   ├── server/        # HTTP/WS/gRPC multiplexed server
│   ├── telephony/     # RTP framer & pacing sender
│   └── tts/           # TTS engine, model management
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
