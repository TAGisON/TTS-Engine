// Package main is the entry point for the TTS-Engine server.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"runtime"
	"syscall"
	"time"

	"github.com/tts-engine/tts-engine/internal/config"
	"github.com/tts-engine/tts-engine/internal/logging"
	"github.com/tts-engine/tts-engine/internal/metrics"
	"github.com/tts-engine/tts-engine/internal/server"
	"github.com/tts-engine/tts-engine/internal/tts"
)

var (
	version   = "0.1.0"
	buildTime = "unknown"
	gitCommit = "unknown"
)

func main() {
	configPath := flag.String("config", "config.yaml", "Path to configuration file")
	showVersion := flag.Bool("version", false, "Show version and exit")
	flag.Parse()

	if *showVersion {
		fmt.Printf("tts-engine %s (commit: %s, built: %s)\n", version, gitCommit, buildTime)
		os.Exit(0)
	}

	// Load configuration
	cfg, err := config.Load(*configPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to load config: %v\n", err)
		os.Exit(1)
	}

	// Initialize structured logging
	logger, err := logging.New(cfg.Logging)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to init logger: %v\n", err)
		os.Exit(1)
	}
	defer logger.Sync()

	logger.Info("starting tts-engine",
		"version", version,
		"commit", gitCommit,
		"build_time", buildTime,
	)

	// CPU optimization: set GOMAXPROCS to available CPUs
	numCPU := runtime.NumCPU()
	prevProcs := runtime.GOMAXPROCS(numCPU)
	logger.Info("cpu_config",
		"num_cpu", numCPU,
		"gomaxprocs", numCPU,
		"prev_gomaxprocs", prevProcs,
		"goarch", runtime.GOARCH,
		"goos", runtime.GOOS,
	)

	// Initialize metrics
	metricsServer := metrics.New(cfg.Metrics)

	// Initialize TTS engine (loads models at startup)
	engine, err := tts.NewEngine(cfg.TTS, logger)
	if err != nil {
		logger.Error("failed to initialize TTS engine", "error", err)
		os.Exit(1)
	}
	defer engine.Close()

	// Set project root so engine can find tools/piper and models/voices
	if wd, err := os.Getwd(); err == nil {
		engine.SetProjectRoot(wd)
	}

	logger.Info("TTS engine initialized", "models_loaded", engine.ModelCount())

	// Create and start server
	srv, err := server.New(cfg, engine, logger, metricsServer)
	if err != nil {
		logger.Error("failed to create server", "error", err)
		os.Exit(1)
	}

	// Graceful shutdown
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		sig := <-sigCh
		logger.Info("received shutdown signal", "signal", sig.String())
		cancel()
	}()

	if err := srv.Start(ctx); err != nil {
		logger.Error("server error", "error", err)
		os.Exit(1)
	}

	// Wait for graceful shutdown
	<-ctx.Done()
	shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer shutdownCancel()

	if err := srv.Shutdown(shutdownCtx); err != nil {
		logger.Error("shutdown error", "error", err)
	}

	logger.Info("tts-engine stopped")
}
