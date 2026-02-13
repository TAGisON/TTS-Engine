# TTS-Engine Dockerfile
# Multi-stage build for minimal production image

# ============ Build Stage ============
FROM golang:1.22-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Cache dependencies
COPY go.mod go.sum* ./
RUN go mod download 2>/dev/null || true

# Copy source
COPY . .

# Build with optimizations
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build \
    -ldflags="-s -w -X main.version=$(git describe --tags --always 2>/dev/null || echo 0.1.0) \
              -X main.buildTime=$(date -u +%Y-%m-%dT%H:%M:%SZ) \
              -X main.gitCommit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" \
    -o /build/tts-engine ./cmd/server

RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build \
    -ldflags="-s -w" \
    -o /build/voicectl ./cmd/voicectl

# ============ Production Stage ============
FROM debian:bookworm-slim AS production

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r tts && useradd -r -g tts -d /app -s /sbin/nologin tts

WORKDIR /app

# Copy binaries
COPY --from=builder /build/tts-engine /app/tts-engine
COPY --from=builder /build/voicectl /app/voicectl

# Copy default config
COPY config.yaml /app/config.yaml

# Create data directories
RUN mkdir -p /app/models /app/data/embeddings /app/logs && \
    chown -R tts:tts /app

# Switch to non-root user
USER tts

# Expose ports
EXPOSE 50051 8080 8081 9090

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["/app/tts-engine", "--version"]

# Default entrypoint
ENTRYPOINT ["/app/tts-engine"]
CMD ["--config", "/app/config.yaml"]
