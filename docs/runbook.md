# Operations Runbook — TTS-Engine

## Service Overview

| Item | Value |
|------|-------|
| Service | TTS-Engine |
| Language | Go 1.22+ |
| Ports | gRPC: 50051, HTTP: 8080, WS: 8081, Metrics: 9090 |
| Health endpoint | `GET /health` |
| Status endpoint | `GET /v1/status` |
| Grafana dashboard | `TTS-Engine Dashboard` (UID: `tts-engine-main`) |

## Startup Checklist

1. Verify model files exist in configured `model_dir`
2. Verify voice embedding store directory is writable
3. Ensure ports 50051/8080/8081/9090 are available
4. Check JWT secret and embedding encryption key are set (production)
5. Confirm Prometheus can scrape `:9090/metrics`

## Health Checks

```bash
# Basic health
curl http://localhost:8080/health
# Expected: {"status": "ok"}

# Full status
curl http://localhost:8080/v1/status
# Returns: models loaded, uptime, queue depth, active connections
```

## Common Incidents

### 1. High Latency (p95 > 150ms)

**Alert**: `HighLatencyP95`

**Diagnosis**:
```bash
# Check queue depth
curl http://localhost:9090/metrics | grep tts_queue_size

# Check active inferences
curl http://localhost:9090/metrics | grep tts_active_inferences

# Check goroutine count
curl http://localhost:9090/metrics | grep go_goroutines
```

**Remediation**:
1. Scale up replicas if queue consistently > 128
2. Reduce `max_concurrent` if memory pressure
3. Check if model warm-up completed (first requests are slower)
4. Consider switching to INT8 quantized models

### 2. High Memory Usage (> 1.8GB)

**Alert**: `HighMemoryUsage`

**Diagnosis**:
```bash
# Go memory stats
curl http://localhost:9090/metrics | grep go_memstats

# Process RSS
curl http://localhost:9090/metrics | grep process_resident_memory
```

**Remediation**:
1. Reduce `resources.max_memory_mb`
2. Lower `resources.queue_size`
3. Reduce number of loaded models
4. Restart the service (graceful: `SIGTERM`)

### 3. High Error Rate (> 5%)

**Alert**: `HighErrorRate`

**Diagnosis**:
```bash
# Check error logs
docker logs tts-engine 2>&1 | grep '"level":"error"' | tail -20

# Check request counters
curl http://localhost:9090/metrics | grep tts_requests_total
```

**Remediation**:
1. Check for malformed input (text too long, invalid language)
2. Verify models are loaded and accessible
3. Check disk space for voice store
4. Review recent deployments for regressions

### 4. RTP Jitter > 10ms

**Diagnosis**:
- Check network path to SIP endpoint
- Verify pacing sender is enabled (`rtp.pacing_enabled: true`)
- Check CPU utilization (jitter increases under CPU pressure)

**Remediation**:
1. Increase `rtp.jitter_buffer_ms` (default: 60)
2. Reduce concurrent synthesis load
3. Move to dedicated CPU cores (K8s resource guarantees)
4. Check for noisy neighbors in shared infrastructure

### 5. Service Down

**Alert**: `TTSEngineDown`

**Diagnosis**:
```bash
# Check container status
docker ps -a | grep tts-engine

# Check logs for crash
docker logs tts-engine --tail 50

# Check K8s pod status
kubectl -n tts get pods -l app=tts-engine
kubectl -n tts describe pod <pod-name>
```

**Remediation**:
1. Check OOM kill: `dmesg | grep -i oom`
2. Check disk space: `df -h`
3. Restart: `docker compose restart tts-engine` or `kubectl -n tts rollout restart deployment/tts-engine`

## Rollback Procedure

### Docker Compose
```bash
# Stop current version
docker compose down

# Update image tag in docker-compose.yml to previous version
# vim docker-compose.yml

# Start previous version
docker compose up -d
```

### Kubernetes
```bash
# View rollout history
kubectl -n tts rollout history deployment/tts-engine

# Rollback to previous revision
kubectl -n tts rollout undo deployment/tts-engine

# Rollback to specific revision
kubectl -n tts rollout undo deployment/tts-engine --to-revision=3

# Verify
kubectl -n tts rollout status deployment/tts-engine
```

## Scaling

### Horizontal (K8s HPA)
- Auto-scales 2–10 replicas based on CPU (70%) and memory (80%)
- Scale-up stabilization: 60s, scale-down: 300s
- Manual override: `kubectl -n tts scale deployment/tts-engine --replicas=5`

### Vertical
- Adjust `resources.profile` in config: `laptop` → `workstation` → `server`
- Update K8s resource limits in deployment.yaml

## Backup & Recovery

### Voice Embeddings
```bash
# Backup
tar czf voices-backup-$(date +%Y%m%d).tar.gz /data/voices/

# Restore
tar xzf voices-backup-YYYYMMDD.tar.gz -C /data/voices/
```

### Models
- Models are stateless; re-download from model registry
- Store model checksums in `models/checksums.sha256`

## On-Call Contacts

| Role | Contact |
|------|---------|
| Primary | TTS-Engine team lead |
| Escalation | Platform engineering |
| Security | Security team (for voice data incidents) |
