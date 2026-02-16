// Package main provides the CLI command for voice model training.
// Supports: train, status, cancel, list, setup operations.
//
// Usage:
//
//	tts-train train --voice-id=my_voice --audio=reference.mp3 [--epochs=500] [--quality=90]
//	tts-train status --job-id=train_my_voice_123456
//	tts-train list
//	tts-train cancel --job-id=train_my_voice_123456
//	tts-train setup
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/tts-engine/tts-engine/internal/config"
	"github.com/tts-engine/tts-engine/internal/logging"
	"github.com/tts-engine/tts-engine/internal/training"
)

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}

	command := os.Args[1]

	// Parse flags after subcommand
	flags := flag.NewFlagSet(command, flag.ExitOnError)

	switch command {
	case "train":
		handleTrain(flags)
	case "status":
		handleStatus(flags)
	case "list":
		handleList()
	case "cancel":
		handleCancel(flags)
	case "setup":
		handleSetup()
	case "help", "--help", "-h":
		printUsage()
	default:
		fmt.Fprintf(os.Stderr, "Unknown command: %s\n", command)
		printUsage()
		os.Exit(1)
	}
}

func handleTrain(flags *flag.FlagSet) {
	voiceID := flags.String("voice-id", "", "Unique voice identifier (required)")
	voiceName := flags.String("voice-name", "", "Human-readable voice name")
	audioPath := flags.String("audio", "", "Path to reference audio file (required)")
	epochs := flags.Int("epochs", 0, "Number of training epochs (0 = use config default)")
	batchSize := flags.Int("batch-size", 0, "Training batch size (0 = use config default)")
	lr := flags.Float64("lr", 0, "Learning rate (0 = use config default)")
	qualityTarget := flags.Float64("quality", 0, "Quality target percentage (0 = use config default)")
	maxHours := flags.Float64("max-hours", 0, "Maximum training time in hours (0 = use config default)")
	baseModel := flags.String("base-model", "", "Base Piper model for fine-tuning")
	configPath := flags.String("config", "config.yaml", "Config file path")
	flags.Parse(os.Args[2:])

	if *voiceID == "" || *audioPath == "" {
		fmt.Fprintf(os.Stderr, "Error: --voice-id and --audio are required\n\n")
		fmt.Fprintf(os.Stderr, "Usage: tts-train train --voice-id=<id> --audio=<path> [options]\n")
		flags.PrintDefaults()
		os.Exit(1)
	}

	if *voiceName == "" {
		*voiceName = *voiceID
	}

	// Resolve audio path
	absAudio, err := filepath.Abs(*audioPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error resolving audio path: %v\n", err)
		os.Exit(1)
	}
	if _, err := os.Stat(absAudio); err != nil {
		fmt.Fprintf(os.Stderr, "Error: audio file not found: %s\n", absAudio)
		os.Exit(1)
	}

	// Load config
	cfg, err := config.Load(*configPath)
	if err != nil {
		cfg, _ = config.LoadDefault()
	}

	logger, _ := logging.New(config.LoggingConfig{Level: "info", Format: "console", Output: "stdout"})
	defer logger.Sync()

	// Get project root
	projectRoot, _ := os.Getwd()

	// Create pipeline
	pipeline, err := training.NewPipeline(cfg.Training, projectRoot, logger)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error creating training pipeline: %v\n", err)
		os.Exit(1)
	}

	// Build overrides
	overrides := &training.JobConfig{}
	if *epochs > 0 {
		overrides.Epochs = *epochs
	}
	if *batchSize > 0 {
		overrides.BatchSize = *batchSize
	}
	if *lr > 0 {
		overrides.LearningRate = *lr
	}
	if *qualityTarget > 0 {
		overrides.QualityTarget = *qualityTarget
	}
	if *maxHours > 0 {
		overrides.MaxTrainingHours = *maxHours
	}
	if *baseModel != "" {
		overrides.BaseModel = *baseModel
	}

	// Register progress callback for CLI output
	pipeline.OnProgress(func(job *training.TrainingJob) {
		printJobProgress(job)
	})

	fmt.Println("╔══════════════════════════════════════════════╗")
	fmt.Println("║         TTS-Engine Voice Training            ║")
	fmt.Println("╚══════════════════════════════════════════════╝")
	fmt.Println()
	fmt.Printf("  Voice ID:    %s\n", *voiceID)
	fmt.Printf("  Voice Name:  %s\n", *voiceName)
	fmt.Printf("  Audio:       %s\n", absAudio)
	fmt.Printf("  CPU Cores:   %d\n", runtime.NumCPU())
	fmt.Println()

	// Start training
	job, err := pipeline.StartTraining(*voiceID, *voiceName, absAudio, overrides)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error starting training: %v\n", err)
		os.Exit(1)
	}

	fmt.Printf("  Job ID:      %s\n", job.ID)
	fmt.Printf("  Epochs:      %d\n", job.Config.Epochs)
	fmt.Printf("  Quality:     %.0f%%\n", job.Config.QualityTarget)
	fmt.Printf("  Max Time:    %.0fh\n", job.Config.MaxTrainingHours)
	fmt.Println()
	fmt.Println("Training started. Progress:")
	fmt.Println(strings.Repeat("─", 60))

	// Wait for completion
	for {
		time.Sleep(2 * time.Second)
		currentJob, err := pipeline.GetJob(job.ID)
		if err != nil {
			break
		}
		if currentJob.Status == training.StatusComplete {
			fmt.Println()
			fmt.Println(strings.Repeat("═", 60))
			fmt.Println("✓ TRAINING COMPLETE!")
			fmt.Printf("  Model:       %s\n", currentJob.OutputModelPath)
			fmt.Printf("  Similarity:  %.1f%%\n", currentJob.Similarity)
			fmt.Printf("  Duration:    %s\n", time.Since(currentJob.StartedAt).Round(time.Second))
			fmt.Println()
			fmt.Printf("Use this voice in synthesis:\n")
			fmt.Printf("  voice_id: \"%s\"\n", *voiceID)
			fmt.Printf("  OR custom_voice_id: \"%s\"\n", *voiceID)
			break
		}
		if currentJob.Status == training.StatusFailed {
			fmt.Println()
			fmt.Println("✗ TRAINING FAILED")
			fmt.Printf("  Error: %s\n", currentJob.ErrorDetail)
			os.Exit(1)
		}
		if currentJob.Status == training.StatusCancelled {
			fmt.Println()
			fmt.Println("⚠ TRAINING CANCELLED")
			os.Exit(0)
		}
	}
}

func handleStatus(flags *flag.FlagSet) {
	jobID := flags.String("job-id", "", "Training job ID")
	voiceID := flags.String("voice-id", "", "Voice ID to check")
	flags.Parse(os.Args[2:])

	cfg, _ := config.LoadDefault()
	logger, _ := logging.New(config.LoggingConfig{Level: "error", Format: "console", Output: "stderr"})
	defer logger.Sync()

	projectRoot, _ := os.Getwd()
	pipeline, err := training.NewPipeline(cfg.Training, projectRoot, logger)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	var job *training.TrainingJob
	if *jobID != "" {
		job, err = pipeline.GetJob(*jobID)
	} else if *voiceID != "" {
		job, err = pipeline.GetJobByVoice(*voiceID)
	} else {
		fmt.Fprintf(os.Stderr, "Error: --job-id or --voice-id required\n")
		os.Exit(1)
	}

	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	data, _ := json.MarshalIndent(job, "", "  ")
	fmt.Println(string(data))
}

func handleList() {
	cfg, _ := config.LoadDefault()
	logger, _ := logging.New(config.LoggingConfig{Level: "error", Format: "console", Output: "stderr"})
	defer logger.Sync()

	projectRoot, _ := os.Getwd()
	pipeline, err := training.NewPipeline(cfg.Training, projectRoot, logger)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	jobs := pipeline.ListJobs()
	if len(jobs) == 0 {
		fmt.Println("No training jobs found.")
		return
	}

	fmt.Printf("%-30s %-15s %-12s %-8s %-10s %-10s\n",
		"JOB ID", "VOICE", "STATUS", "PROG", "SIMILARITY", "STARTED")
	fmt.Println(strings.Repeat("─", 95))
	for _, j := range jobs {
		fmt.Printf("%-30s %-15s %-12s %5.1f%% %9.1f%% %-10s\n",
			j.ID, j.VoiceID, j.Status, j.Progress, j.Similarity,
			j.StartedAt.Format("15:04:05"))
	}
}

func handleCancel(flags *flag.FlagSet) {
	jobID := flags.String("job-id", "", "Training job ID to cancel")
	flags.Parse(os.Args[2:])

	if *jobID == "" {
		fmt.Fprintf(os.Stderr, "Error: --job-id required\n")
		os.Exit(1)
	}

	cfg, _ := config.LoadDefault()
	logger, _ := logging.New(config.LoggingConfig{Level: "error", Format: "console", Output: "stderr"})
	defer logger.Sync()

	projectRoot, _ := os.Getwd()
	pipeline, err := training.NewPipeline(cfg.Training, projectRoot, logger)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	if err := pipeline.CancelJob(*jobID); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	fmt.Printf("Training job %s cancelled.\n", *jobID)
}

func handleSetup() {
	fmt.Println("Setting up training environment...")

	// Find Python
	pythonNames := []string{"python3", "python", "py"}
	if runtime.GOOS == "windows" {
		pythonNames = []string{"python", "python3", "py"}
	}

	var pythonPath string
	for _, name := range pythonNames {
		path, err := exec.LookPath(name)
		if err == nil {
			pythonPath = path
			break
		}
	}

	if pythonPath == "" {
		fmt.Println("✗ Python not found. Please install Python 3.8+ and add to PATH.")
		os.Exit(1)
	}

	// Verify Python version
	out, err := exec.Command(pythonPath, "--version").Output()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error checking Python version: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("✓ Found %s: %s\n", pythonPath, strings.TrimSpace(string(out)))

	// Run setup script
	setupScript := filepath.Join("scripts", "training", "setup.py")
	if _, err := os.Stat(setupScript); err != nil {
		fmt.Fprintf(os.Stderr, "Error: setup script not found: %s\n", setupScript)
		os.Exit(1)
	}

	cmd := exec.Command(pythonPath, setupScript)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		fmt.Fprintf(os.Stderr, "\nSetup failed: %v\n", err)
		os.Exit(1)
	}

	fmt.Println("\n✓ Training environment setup complete!")
}

func printJobProgress(job *training.TrainingJob) {
	bar := createProgressBar(job.Progress, 40)
	fmt.Printf("\r  %s %5.1f%% | %s", bar, job.Progress, job.CurrentStep)
	if job.CurrentEpoch > 0 {
		fmt.Printf(" | Epoch %d/%d", job.CurrentEpoch, job.TotalEpochs)
	}
	if job.TrainingLoss > 0 {
		fmt.Printf(" | Loss: %.4f", job.TrainingLoss)
	}
	if job.ETA > 0 {
		fmt.Printf(" | ETA: %s", formatDuration(job.ETA))
	}
	fmt.Print("          ") // Clear trailing chars
}

func createProgressBar(progress float64, width int) string {
	filled := int(progress / 100.0 * float64(width))
	if filled > width {
		filled = width
	}
	if filled < 0 {
		filled = 0
	}
	bar := strings.Repeat("█", filled) + strings.Repeat("░", width-filled)
	return "[" + bar + "]"
}

func formatDuration(d time.Duration) string {
	if d < time.Minute {
		return fmt.Sprintf("%.0fs", d.Seconds())
	}
	if d < time.Hour {
		return fmt.Sprintf("%dm %ds", int(d.Minutes()), int(d.Seconds())%60)
	}
	return fmt.Sprintf("%dh %dm", int(d.Hours()), int(d.Minutes())%60)
}

func printUsage() {
	fmt.Println("tts-train - Voice Model Training CLI for TTS-Engine")
	fmt.Println()
	fmt.Println("Commands:")
	fmt.Println("  train    Start voice model training")
	fmt.Println("  status   Check training job status")
	fmt.Println("  list     List all training jobs")
	fmt.Println("  cancel   Cancel a running training job")
	fmt.Println("  setup    Setup Python training environment")
	fmt.Println()
	fmt.Println("Train Usage:")
	fmt.Println("  tts-train train --voice-id=<id> --audio=<path> [options]")
	fmt.Println()
	fmt.Println("Options:")
	fmt.Println("  --voice-id     Unique voice identifier (required)")
	fmt.Println("  --voice-name   Human-readable name")
	fmt.Println("  --audio        Path to reference audio file (required)")
	fmt.Println("  --epochs       Training epochs (default: 500)")
	fmt.Println("  --batch-size   Batch size (default: 4)")
	fmt.Println("  --lr           Learning rate (default: 0.0001)")
	fmt.Println("  --quality      Quality target % (default: 90)")
	fmt.Println("  --max-hours    Max training time in hours (default: 12)")
	fmt.Println("  --base-model   Base Piper model (default: en_US-lessac-medium)")
	fmt.Println()
	fmt.Println("Examples:")
	fmt.Println("  tts-train train --voice-id=john --audio=john_sample.mp3")
	fmt.Println("  tts-train train --voice-id=priya --audio=priya.wav --epochs=1000 --quality=95")
	fmt.Println("  tts-train status --voice-id=john")
	fmt.Println("  tts-train list")
}
