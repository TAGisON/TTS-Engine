# Design Tradeoffs

This document explains the key design tradeoffs made in TTS-Engine and the rationale behind each decision.

## 1. Go vs Python Runtime

**Decision**: Go for all runtime code; no Python on the hot path.

| Factor | Go | Python |
|--------|-----|--------|
| Goroutine scheduling | <1μs | Thread/asyncio overhead |
| Memory per connection | ~8KB | ~1MB+ |
| Binary deployment | Single static binary | venv + pip + dependencies |
| Concurrency model | Native goroutines + channels | GIL + asyncio/threading |
| ONNX Runtime | cgo FFI | Native bindings |
| Cold start | ~50ms | 2-5s (import overhead) |

**Tradeoff**: Harder to prototype ML features; must use cgo for ONNX Runtime. Accepted because latency and deployment simplicity are hard requirements.

## 2. Piper TTS vs Coqui/VITS

**Decision**: Piper TTS (VITS2 via ONNX) as primary engine.

**Why Piper**:
- ONNX-native from the start (no PyTorch dependency)
- INT8 quantizable for CPU (15–63MB models)
- Active Indic language model community
- Sub-30ms inference on 4-core CPU for short sentences

**Why not Coqui**:
- Python-only runtime (violates no-Python constraint)
- Heavier models (100MB+)
- Discontinued/forked project

**Tradeoff**: Less flexibility in model architecture. Mitigated by eSpeak-ng fallback for unsupported languages.

## 3. eSpeak-ng as Fallback (Not Secondary Engine)

**Decision**: eSpeak-ng provides phonemizer input and emergency fallback, not quality synthesis.

**Why**: At <5ms latency and 100+ languages, eSpeak-ng guarantees *something always speaks*. Quality is poor (formant synthesis) but acceptable for:
- Languages without Piper models
- System overload / circuit-breaking scenarios
- Phoneme generation for Piper's grapheme-to-phoneme pipeline

**Tradeoff**: Users may hear quality drop on unsupported languages. Acceptable because silent failure is worse.

## 4. ECAPA-TDNN (192-dim) vs X-Vector / Resemblyzer

**Decision**: ECAPA-TDNN from SpeechBrain, 192-dimensional embeddings.

| Factor | ECAPA-TDNN | X-Vector | Resemblyzer |
|--------|-----------|----------|-------------|
| Embedding dim | 192 | 512 | 256 |
| CPU inference | ~50ms/5s clip | ~80ms | ~100ms (Python) |
| Quality (EER) | 0.95% | 2.3% | 3.1% |
| ONNX export | Supported | Supported | Python-only |
| Model size | ~25MB | ~20MB | ~17MB |

**Tradeoff**: Slightly larger model than X-Vector, but significantly better speaker discrimination. The 192-dim embedding is compact enough for encrypted at-rest storage.

## 5. Table-Based μ-law vs Formula Computation

**Decision**: Pre-computed 65,536-entry encode table + 256-entry decode table.

**Why**:
- Table lookup: ~2ns per sample (L1 cache hit)
- Formula: ~15ns per sample (log, multiply, branch)
- At 8kHz, processing 160 samples per 20ms frame: 320ns vs 2.4μs
- Zero allocations, zero branches in hot path

**Tradeoff**: 128KB table memory (encode: 64K × 2B = 128KB). Trivial cost given >512MB service memory budget. Tables initialized once at `init()`.

## 6. Lock-Free Ring Buffer vs Mutex-Protected Queue

**Decision**: Lock-free SPMC (single-producer, multiple-consumer) ring buffer with atomic CAS.

**Why**:
- RTP pacing sender reads on tight timer (~20ms intervals)
- Mutex contention under concurrent WebSocket + RTP readers causes jitter spikes
- Lock-free achieves <1μs read latency vs 5-50μs with mutex contention

**Design**:
- Power-of-2 capacity for bitwise modulo
- Cache-line padding (64 bytes) prevents false sharing
- Three backpressure policies: reject, drop-oldest, warn
- `sync.Pool` for chunk allocation recycling

**Tradeoff**: More complex implementation; subtle correctness requirements. Mitigated by extensive concurrent tests (4-writer stress test, race detector).

## 7. RTP Pacing Sender: Busy-Wait vs sleep()

**Decision**: Hybrid busy-wait with `time.Sleep` for sub-millisecond pacing accuracy.

**Why**:
- `time.Sleep` granularity on Linux: ~1ms (depends on HZ, typically 1-4ms)
- RTP requires 20ms ± <1ms packet spacing for jitter < 10ms
- Approach: sleep for 90% of interval, busy-wait for remaining 10%

```
[────── time.Sleep(18ms) ──────][── busy-wait 2ms ──]
                                      ↑ send packet
```

**Tradeoff**: 2ms of CPU spinning per RTP frame. At one stream = 50 frames/s × 2ms = 100ms/s = 10% of one core. Acceptable for ≤4 concurrent streams; documented as scaling limit.

## 8. Sinc Resampler (Pure Go) vs libsoxr (C)

**Decision**: Pure Go sinc resampler with option for libsoxr via cgo.

**Why**:
- libsoxr is higher quality (SoX-level) but requires C library
- Pure Go sinc resampler: 16-tap windowed sinc with Hann window
- Quality: sufficient for speech (not music production)
- Eliminates libsoxr dependency for minimal Docker images

**Quality comparison** (22050 → 8000 Hz, speech signal):
| Metric | Pure Go Sinc | libsoxr HQ | Linear |
|--------|-------------|-------------|--------|
| THD+N | -72 dB | -96 dB | -45 dB |
| Passband ripple | ±0.3 dB | ±0.01 dB | ±2 dB |
| CPU per frame | 3ms | 1ms | 0.5ms |

**Tradeoff**: Lower audio quality than libsoxr but avoids C dependency. Linear resampler available for ultra-low-latency scenarios where quality is secondary.

## 9. AES-256-GCM Encryption vs At-Rest Volume Encryption

**Decision**: Per-embedding AES-256-GCM encryption at the application layer.

**Why**:
- Volume-level encryption (LUKS, EBS encryption) protects at storage layer
- Application-level encryption means embeddings are encrypted even in:
  - Backups
  - Database dumps
  - Log files (if accidentally logged)
  - Memory dumps (encrypted until needed)
- AES-256-GCM provides authentication (tamper detection)

**Tradeoff**: ~0.5ms overhead per encrypt/decrypt operation. Negligible since voice lookups are infrequent (once per synthesis session, not per frame).

## 10. Multiplexed Server vs Separate Processes

**Decision**: Single Go binary serving gRPC, HTTP, and WebSocket on different ports.

**Why**:
- Shared in-process state: model cache, voice store, metrics
- Single binary deployment (Docker, K8s)
- Goroutine-based concurrency handles all protocols efficiently
- Shared worker pool prevents resource over-subscription

**Tradeoff**: Single failure domain (one crash affects all protocols). Mitigated by:
- Readiness/liveness probes with separate health checks
- Graceful shutdown with connection draining
- K8s rolling update with `maxUnavailable: 0`

## 11. JSON Config File vs Environment Variables vs etcd

**Decision**: JSON config file with environment variable overrides for secrets.

**Why**:
- Config file: structured, validated at startup, version-controllable
- Env vars: secrets only (JWT_SECRET, EMBEDDING_KEY) — not committed to repo
- Not etcd/Consul: adds dependency, complexity; static config is sufficient at current scale

**Tradeoff**: No dynamic config reload without restart. Acceptable because:
- Config changes are infrequent (model paths, resource profiles)
- K8s ConfigMap changes trigger rolling restart automatically
- Runtime-tunable values (log level) can be added later via admin endpoint

## 12. Custom Prometheus Exporter vs prometheus/client_golang

**Decision**: Custom text format exporter for core TTS metrics; standard client_golang for Go runtime metrics.

**Why**:
- Custom exporter avoids histogram bucket overhead (exposition format is simpler)
- Exact percentile calculation from ring buffer of last 10,000 samples
- Standard Go runtime metrics (goroutines, GC, memory) from default collector

**Tradeoff**: Non-standard histogram representation. Prometheus can still scrape and alert; Grafana queries use gauge-type metrics instead of histogram_quantile().

## Summary Matrix

| Decision | Optimized For | Sacrificed |
|----------|--------------|------------|
| Go runtime | Latency, deployment | ML prototyping speed |
| Piper TTS | CPU performance, model size | Model flexibility |
| Table μ-law | Throughput (zero-alloc) | 128KB memory |
| Lock-free ring buffer | Jitter, concurrent reads | Code complexity |
| Busy-wait pacing | Sub-ms timing accuracy | CPU usage (10%/stream) |
| Pure Go sinc | Dependency-free | Audio quality vs libsoxr |
| Per-embedding encryption | Defense in depth | 0.5ms per operation |
| Single binary | Deployment simplicity | Blast radius |
