# Changelog

All notable changes to TTS-Engine will be documented in this file.

## [0.1.0] - 2026-02-12

### Added
- Initial architecture document with runtime justification (Go 1.22+)
- Chosen TTS backends: Piper (primary), eSpeak-ng (fallback)
- Speaker embedding model: ECAPA-TDNN via ONNX
- Latency budget breakdown (≤50ms first chunk, ≤150ms full sentence)
- Concurrency model with bounded channels and backpressure
- Indian multilingual support matrix (8 languages)
- Code-mixing strategy via per-segment phonemization
- Project structure with all module directories
- gRPC proto definitions for TTS and Voice management services
- WebSocket JSON schema definitions
- REST OpenAPI specification
- Core audio DSP: μ-law encoder (table-based), resampler, ring buffer
- RTP framer with jitter compensation and pacing scheduler
- TTS engine with ONNX Runtime integration
- Voice embedding pipeline (ingest, preprocess, store, delete)
- gRPC server implementation
- WebSocket server implementation
- REST/HTTP server with JWT authentication
- Prometheus metrics and OpenTelemetry tracing
- Structured JSON logging with correlation IDs
- Dockerfile and docker-compose.yml
- Kubernetes manifests (deployment, service, HPA, configmap)
- GitHub Actions CI pipeline
- Unit tests for all core modules
- Integration and E2E test framework
- Performance harness (N-caller simulation, CSV+HTML reports)
- Makefile with full build/test/release automation
- Security: TLS, JWT auth, embedding encryption
- Consent templates and deletion flow documentation
- Prometheus alert rules and Grafana dashboard JSON
- Incident runbook and rollback procedures
- Voice onboarding guide
- Tradeoffs and mitigations document
