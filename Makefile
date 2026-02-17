.PHONY: all build build-linux build-linux-arm64 test lint bench docker clean run help proto fmt vet coverage e2e perf report voicectl

# --- Variables ---
BINARY      := tts-engine
CLI_BINARY  := voicectl
MODULE      := github.com/tts-engine/tts-engine
VERSION     ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo "dev")
BUILD_TIME  := $(shell date -u +%Y-%m-%dT%H:%M:%SZ)
GIT_COMMIT  := $(shell git rev-parse --short HEAD 2>/dev/null || echo "unknown")
LDFLAGS     := -s -w -X main.version=$(VERSION) -X main.buildTime=$(BUILD_TIME) -X main.gitCommit=$(GIT_COMMIT)
GO          := go
GOFLAGS     ?= -race
DOCKER_TAG  ?= $(BINARY):$(VERSION)
REPORT_FILE := progress-report.json

# --- Default ---
all: lint test build ## Run lint, test, and build

# --- Build ---
build: ## Build the server binary
	@echo "==> Building $(BINARY)..."
	CGO_ENABLED=0 $(GO) build -ldflags="$(LDFLAGS)" -o bin/$(BINARY) ./cmd/server
	@echo "==> Built bin/$(BINARY)"

build-linux: ## Build the server binary for Linux (amd64)
	@echo "==> Building $(BINARY) for Linux..."
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 $(GO) build -ldflags="$(LDFLAGS)" -o bin/$(BINARY)-linux-amd64 ./cmd/server
	@echo "==> Built bin/$(BINARY)-linux-amd64"

build-linux-arm64: ## Build the server binary for Linux (arm64)
	@echo "==> Building $(BINARY) for Linux ARM64..."
	CGO_ENABLED=0 GOOS=linux GOARCH=arm64 $(GO) build -ldflags="$(LDFLAGS)" -o bin/$(BINARY)-linux-arm64 ./cmd/server
	@echo "==> Built bin/$(BINARY)-linux-arm64"

voicectl: ## Build the voicectl CLI
	@echo "==> Building $(CLI_BINARY)..."
	CGO_ENABLED=0 $(GO) build -ldflags="-s -w" -o bin/$(CLI_BINARY) ./cmd/voicectl
	@echo "==> Built bin/$(CLI_BINARY)"

# --- Test ---
test: ## Run unit tests with race detection
	@echo "==> Running unit tests..."
	$(GO) test $(GOFLAGS) -v -count=1 -timeout=120s ./internal/...

test-short: ## Run tests in short mode
	$(GO) test -short -count=1 -timeout=60s ./internal/...

coverage: ## Run tests with coverage report
	@echo "==> Running tests with coverage..."
	$(GO) test $(GOFLAGS) -coverprofile=coverage.out -covermode=atomic ./internal/...
	$(GO) tool cover -func=coverage.out
	$(GO) tool cover -html=coverage.out -o coverage.html
	@echo "==> Coverage report: coverage.html"

e2e: build ## Run end-to-end tests
	@echo "==> Running E2E tests..."
	$(GO) test -v -count=1 -timeout=300s -tags=e2e ./tests/e2e/...

# --- Quality ---
lint: fmt vet ## Run all linters
	@echo "==> Lint passed"

fmt: ## Check code formatting
	@echo "==> Checking formatting..."
	@unformatted=$$(gofmt -l .); \
	if [ -n "$$unformatted" ]; then \
		echo "Unformatted files:"; echo "$$unformatted"; exit 1; \
	fi

vet: ## Run go vet
	@echo "==> Running go vet..."
	$(GO) vet ./...

# --- Benchmark ---
bench: ## Run performance benchmarks
	@echo "==> Running benchmarks..."
	$(GO) test -bench=. -benchmem -count=3 -timeout=300s \
		./internal/audio/... \
		./internal/telephony/... \
		./internal/tts/... \
		| tee benchmark-results.txt

perf: build ## Run performance harness (4 callers, 30s)
	@echo "==> Running performance harness..."
	$(GO) run ./tools/perfharness \
		-url http://localhost:8080/v1/synthesize \
		-callers 4 \
		-duration 30s \
		-output perf-report.json \
		-format json
	@echo "==> Performance report: perf-report.json"

# --- Proto ---
proto: ## Generate protobuf code
	@echo "==> Generating protobuf..."
	protoc --go_out=. --go_opt=paths=source_relative \
		--go-grpc_out=. --go-grpc_opt=paths=source_relative \
		api/proto/ttsengine/v1/tts.proto
	@echo "==> Protobuf generated"

# --- Docker ---
docker: ## Build Docker image
	@echo "==> Building Docker image $(DOCKER_TAG)..."
	docker build -t $(DOCKER_TAG) .
	@echo "==> Built $(DOCKER_TAG)"

docker-run: docker ## Run the full stack with docker-compose
	docker compose up -d
	@echo "==> Stack running. Grafana: http://localhost:3000  API: http://localhost:8080"

docker-stop: ## Stop docker-compose stack
	docker compose down -v

# --- Run ---
run: build ## Build and run locally
	@echo "==> Starting TTS-Engine..."
	./bin/$(BINARY) -config config.yaml

# --- Progress Report ---
report: ## Generate machine-readable progress report
	@echo "==> Generating progress report..."
	@echo '{'                                                     >  $(REPORT_FILE)
	@echo '  "project": "TTS-Engine",'                            >> $(REPORT_FILE)
	@echo '  "version": "$(VERSION)",'                            >> $(REPORT_FILE)
	@echo '  "commit": "$(GIT_COMMIT)",'                          >> $(REPORT_FILE)
	@echo '  "build_time": "$(BUILD_TIME)",'                      >> $(REPORT_FILE)
	@echo '  "steps": ['                                           >> $(REPORT_FILE)
	@echo '    {"name": "build",       "status": "pending"},'     >> $(REPORT_FILE)
	@echo '    {"name": "unit_tests",  "status": "pending"},'     >> $(REPORT_FILE)
	@echo '    {"name": "lint",        "status": "pending"},'     >> $(REPORT_FILE)
	@echo '    {"name": "benchmarks",  "status": "pending"},'     >> $(REPORT_FILE)
	@echo '    {"name": "docker",      "status": "pending"},'     >> $(REPORT_FILE)
	@echo '    {"name": "e2e",         "status": "pending"}'      >> $(REPORT_FILE)
	@echo '  ]'                                                    >> $(REPORT_FILE)
	@echo '}'                                                      >> $(REPORT_FILE)
	@echo "==> Report: $(REPORT_FILE)"

# --- Clean ---
clean: ## Remove build artifacts
	rm -rf bin/ coverage.out coverage.html benchmark-results.txt perf-report.json $(REPORT_FILE)
	$(GO) clean -cache -testcache

# --- Help ---
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'
