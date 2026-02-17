# Build Linux binary script
$env:CGO_ENABLED = "0"
$env:GOOS = "linux"
$env:GOARCH = "amd64"

# Get git commit (fallback to 'unknown' if git fails)
try {
    $gitCommit = git rev-parse --short HEAD 2>$null
    if (-not $gitCommit) { $gitCommit = 'unknown' }
} catch {
    $gitCommit = 'unknown'
}

# Get current timestamp
$buildTime = (Get-Date).ToString('yyyy-MM-ddTHH:mm:ssZ')

# Build the binary
go build -ldflags="-s -w -X main.version=dev -X main.buildTime=$buildTime -X main.gitCommit=$gitCommit" -o bin/tts-engine-linux-amd64 ./cmd/server

Write-Host "Linux binary built: bin/tts-engine-linux-amd64"