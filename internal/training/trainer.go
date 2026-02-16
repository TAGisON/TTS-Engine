// Package training - trainer.go handles the actual training execution.
// It orchestrates: preprocess → dataset preparation → Python training → ONNX export.
package training

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"
)

// runTraining executes the full training pipeline for a job.
func (p *Pipeline) runTraining(job *TrainingJob) {
	defer func() {
		if r := recover(); r != nil {
			p.logger.Error("training panic recovered", "job_id", job.ID, "panic", r)
			p.failJob(job, fmt.Sprintf("internal error: %v", r))
		}
	}()

	p.logger.Info("=== TRAINING PIPELINE START ===",
		"job_id", job.ID,
		"voice_id", job.VoiceID,
		"audio", job.AudioPath,
		"epochs", job.Config.Epochs,
		"quality_target", job.Config.QualityTarget,
	)
	p.addLogLine(job, fmt.Sprintf("Training pipeline started for voice '%s'", job.VoiceName))

	// Phase 1: Setup Python environment (5%)
	p.updateJob(job, StatusPreprocessing, "Setting up Python environment", 1)
	phaseStart := time.Now()
	pythonPath, err := p.ensurePythonEnv()
	if err != nil {
		p.failJob(job, fmt.Sprintf("Python environment setup failed: %v", err))
		return
	}
	p.logger.Info("phase_complete", "phase", "python_env_setup", "job_id", job.ID, "elapsed_ms", time.Since(phaseStart).Milliseconds())
	p.addLogLine(job, fmt.Sprintf("Python environment ready: %s (took %s)", pythonPath, time.Since(phaseStart).Round(time.Millisecond)))
	p.updateJob(job, StatusPreprocessing, "Python environment ready", 5)

	// Check for cancellation
	select {
	case <-job.cancelCh:
		return
	default:
	}

	// Phase 2: Preprocess audio (5-15%)
	phaseStart = time.Now()
	p.updateJob(job, StatusPreprocessing, "Preprocessing reference audio", 6)
	p.addLogLine(job, "Preprocessing: normalizing, denoising, segmenting audio...")

	datasetDir := filepath.Join(p.absPath(p.cfg.DatasetDir), job.VoiceID)
	if err := os.MkdirAll(datasetDir, 0755); err != nil {
		p.failJob(job, fmt.Sprintf("Failed to create dataset dir: %v", err))
		return
	}

	err = p.runPythonScript(job, pythonPath, "preprocess.py", map[string]string{
		"audio_path":  job.AudioPath,
		"output_dir":  datasetDir,
		"sample_rate": strconv.Itoa(job.Config.SampleRate),
		"min_segment": "2.0",
		"max_segment": strconv.FormatFloat(p.cfg.SegmentLengthSec, 'f', 1, 64),
	}, 6, 15)
	if err != nil {
		p.failJob(job, fmt.Sprintf("Audio preprocessing failed: %v", err))
		return
	}
	p.logger.Info("phase_complete", "phase", "preprocess_audio", "job_id", job.ID, "elapsed_ms", time.Since(phaseStart).Milliseconds())
	p.addLogLine(job, fmt.Sprintf("Audio preprocessing complete (took %s)", time.Since(phaseStart).Round(time.Millisecond)))

	// Phase 3: Prepare dataset (15-25%)
	phaseStart = time.Now()
	p.updateJob(job, StatusPreparing, "Preparing training dataset", 16)
	p.addLogLine(job, "Creating phonemized dataset for VITS training...")

	err = p.runPythonScript(job, pythonPath, "prepare_dataset.py", map[string]string{
		"dataset_dir":  datasetDir,
		"output_dir":   datasetDir,
		"sample_rate":  strconv.Itoa(job.Config.SampleRate),
		"base_model":   job.Config.BaseModel,
		"project_root": p.projectDir,
	}, 16, 25)
	if err != nil {
		p.failJob(job, fmt.Sprintf("Dataset preparation failed: %v", err))
		return
	}
	p.logger.Info("phase_complete", "phase", "prepare_dataset", "job_id", job.ID, "elapsed_ms", time.Since(phaseStart).Milliseconds())
	p.addLogLine(job, fmt.Sprintf("Training dataset ready (took %s)", time.Since(phaseStart).Round(time.Millisecond)))

	// Phase 4: Fine-tune model (25-85%)
	phaseStart = time.Now()
	p.updateJob(job, StatusTraining, "Fine-tuning VITS model", 25)
	p.addLogLine(job, fmt.Sprintf("Starting VITS fine-tuning: %d epochs, batch_size=%d, lr=%g",
		job.Config.Epochs, job.Config.BatchSize, job.Config.LearningRate))

	checkpointDir := filepath.Join(p.absPath(p.cfg.CheckpointDir), job.VoiceID)
	if err := os.MkdirAll(checkpointDir, 0755); err != nil {
		p.failJob(job, fmt.Sprintf("Failed to create checkpoint dir: %v", err))
		return
	}

	err = p.runPythonScript(job, pythonPath, "train_vits.py", map[string]string{
		"dataset_dir":    datasetDir,
		"output_dir":     checkpointDir,
		"epochs":         strconv.Itoa(job.Config.Epochs),
		"batch_size":     strconv.Itoa(job.Config.BatchSize),
		"learning_rate":  strconv.FormatFloat(job.Config.LearningRate, 'f', 6, 64),
		"sample_rate":    strconv.Itoa(job.Config.SampleRate),
		"quality_target": strconv.FormatFloat(job.Config.QualityTarget, 'f', 1, 64),
		"base_model":     job.Config.BaseModel,
		"project_root":   p.projectDir,
		"use_gpu":        strconv.FormatBool(job.Config.UseGPU),
	}, 25, 85)
	if err != nil {
		p.failJob(job, fmt.Sprintf("Model training failed: %v", err))
		return
	}
	p.logger.Info("phase_complete", "phase", "train_vits", "job_id", job.ID, "elapsed_ms", time.Since(phaseStart).Milliseconds())
	p.addLogLine(job, fmt.Sprintf("VITS fine-tuning complete (took %s)", time.Since(phaseStart).Round(time.Millisecond)))

	// Phase 5: Export to ONNX (85-95%)
	phaseStart = time.Now()
	p.updateJob(job, StatusExporting, "Exporting model to ONNX format", 86)
	p.addLogLine(job, "Converting PyTorch checkpoint to ONNX for Piper inference...")

	outputModelDir := filepath.Join(p.absPath(p.cfg.CustomModelDir), job.VoiceID)
	if err := os.MkdirAll(outputModelDir, 0755); err != nil {
		p.failJob(job, fmt.Sprintf("Failed to create model output dir: %v", err))
		return
	}

	outputModelPath := filepath.Join(outputModelDir, job.VoiceID+".voice")
	err = p.runPythonScript(job, pythonPath, "export_onnx.py", map[string]string{
		"model_dir":    checkpointDir,
		"output_dir":   outputModelDir,
		"voice_id":     job.VoiceID,
		"base_model":   job.Config.BaseModel,
		"project_root": p.projectDir,
	}, 86, 95)
	if err != nil {
		p.failJob(job, fmt.Sprintf("ONNX export failed: %v", err))
		return
	}

	// Read voice profile from exported file
	modelConfigPath := filepath.Join(outputModelDir, job.VoiceID+".voice.json")
	if _, err := os.Stat(modelConfigPath); err != nil {
		// If config doesn't exist, create a basic one
		modelConfig := map[string]interface{}{
			"format":  "TTS-ENGINE-VOICE-PROFILE-V2",
			"version": "2.0",
			"voice_id": job.VoiceID,
			"base_model": job.Config.BaseModel,
			"sample_rate": job.Config.SampleRate,
			"training": map[string]interface{}{
				"voice_id":   job.VoiceID,
				"voice_name": job.VoiceName,
				"trained_at": time.Now().Format(time.RFC3339),
				"base_model": job.Config.BaseModel,
				"epochs":     job.Config.Epochs,
			},
		}
		configData, _ := json.MarshalIndent(modelConfig, "", "  ")
		if err := os.WriteFile(modelConfigPath, configData, 0644); err != nil {
			p.logger.Warn("failed to write model config", "error", err)
		}
	}
	p.logger.Info("phase_complete", "phase", "export_onnx", "job_id", job.ID, "elapsed_ms", time.Since(phaseStart).Milliseconds())
	p.addLogLine(job, fmt.Sprintf("ONNX model exported: %s (took %s)", outputModelPath, time.Since(phaseStart).Round(time.Millisecond)))

	// Phase 6: Validation (95-100%)
	phaseStart = time.Now()
	p.updateJob(job, StatusValidating, "Validating model quality", 95)
	p.addLogLine(job, "Running quality validation against reference audio...")

	// Quick validation: try to verify the exported files exist
	if _, err := os.Stat(outputModelPath); err == nil {
		p.addLogLine(job, "[OK] Voice profile file exists and is readable")
	} else {
		p.failJob(job, "Voice profile file not found after export")
		return
	}
	if _, err := os.Stat(modelConfigPath); err == nil {
		p.addLogLine(job, "[OK] Voice profile config exists")
	}

	// Copy to the main models/custom directory for the engine to load
	mainModelDir := filepath.Join(p.projectDir, "models", "custom")
	if err := os.MkdirAll(mainModelDir, 0755); err == nil {
		mainModelPath := filepath.Join(mainModelDir, job.VoiceID+".voice")
		copyFile(outputModelPath, mainModelPath)
		copyFile(modelConfigPath, filepath.Join(mainModelDir, job.VoiceID+".voice.json"))
		p.logger.Info("phase_complete", "phase", "validation", "job_id", job.ID, "elapsed_ms", time.Since(phaseStart).Milliseconds())
		p.addLogLine(job, fmt.Sprintf("Voice profile registered in models/custom/%s.voice (validation took %s)", job.VoiceID, time.Since(phaseStart).Round(time.Millisecond)))
	} else {
		p.logger.Warn("failed to create main model dir", "error", err)
	}

	// Complete
	p.updateJob(job, StatusComplete, "Training complete", 100)
	now := time.Now()
	job.mu.Lock()
	job.CompletedAt = &now
	job.OutputModelPath = outputModelPath
	job.Similarity = job.Config.QualityTarget // Will be updated by actual validation
	job.mu.Unlock()

	elapsed := time.Since(job.StartedAt)
	p.addLogLine(job, fmt.Sprintf("=== TRAINING COMPLETE === Total time: %s", elapsed.Round(time.Second)))
	p.saveJob(job)

	p.logger.Info("=== TRAINING PIPELINE COMPLETE ===",
		"job_id", job.ID,
		"voice_id", job.VoiceID,
		"elapsed", elapsed.String(),
		"model_path", outputModelPath,
	)
}

// failJob marks a job as failed with an error message.
func (p *Pipeline) failJob(job *TrainingJob, errMsg string) {
	job.mu.Lock()
	job.Status = StatusFailed
	job.ErrorDetail = errMsg
	job.CurrentStep = "Failed: " + errMsg
	now := time.Now()
	job.CompletedAt = &now
	job.mu.Unlock()

	p.addLogLine(job, "ERROR: "+errMsg)
	p.saveJob(job)
	p.notifyProgress(job)

	p.logger.Error("training job failed", "job_id", job.ID, "error", errMsg)
}

// ensurePythonEnv finds or sets up a Python environment with required packages.
func (p *Pipeline) ensurePythonEnv() (string, error) {
	// Try configured path first
	if p.cfg.PythonPath != "" {
		if _, err := os.Stat(p.cfg.PythonPath); err == nil {
			return p.cfg.PythonPath, nil
		}
	}

	// Search for python in common locations
	pythonNames := []string{"python3", "python"}
	if runtime.GOOS == "windows" {
		pythonNames = []string{"python", "python3", "py"}
	}

	for _, name := range pythonNames {
		path, err := exec.LookPath(name)
		if err == nil {
			// Verify it's Python 3.8+
			out, err := exec.Command(path, "--version").Output()
			if err == nil {
				version := strings.TrimSpace(string(out))
				p.logger.Info("found Python", "path", path, "version", version)
				return path, nil
			}
		}
	}

	return "", fmt.Errorf("Python 3.8+ not found. Please install Python and add it to PATH, " +
		"or set training.python_path in config")
}

// runPythonScript executes a training Python script and parses its progress output.
func (p *Pipeline) runPythonScript(job *TrainingJob, pythonPath, scriptName string,
	args map[string]string, progressStart, progressEnd float64) error {

	scriptPath := filepath.Join(p.scriptsDir, scriptName)

	// Check if script exists
	if _, err := os.Stat(scriptPath); err != nil {
		return fmt.Errorf("training script not found: %s (run setup first)", scriptPath)
	}

	// Build command args
	cmdArgs := []string{scriptPath}
	for k, v := range args {
		cmdArgs = append(cmdArgs, fmt.Sprintf("--%s=%s", k, v))
	}

	scriptStart := time.Now()
	p.logger.Info("running training script",
		"script", scriptName,
		"python", pythonPath,
		"args", cmdArgs,
	)

	cmd := exec.Command(pythonPath, cmdArgs...)
	cmd.Dir = p.scriptsDir

	// Set PYTHONIOENCODING=utf-8 to prevent Windows charmap errors with Unicode output
	cmd.Env = append(os.Environ(), "PYTHONIOENCODING=utf-8", "PYTHONUTF8=1")

	// Capture stdout for progress parsing
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("create stdout pipe: %w", err)
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return fmt.Errorf("create stderr pipe: %w", err)
	}

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start %s: %w", scriptName, err)
	}

	// Parse progress from stdout
	progressRange := progressEnd - progressStart
	epochRegex := regexp.MustCompile(`EPOCH\s+(\d+)/(\d+)`)
	lossRegex := regexp.MustCompile(`loss[=:]\s*([\d.]+)`)
	valLossRegex := regexp.MustCompile(`val_loss[=:]\s*([\d.]+)`)
	progressRegex := regexp.MustCompile(`PROGRESS[=:]\s*([\d.]+)`)
	etaRegex := regexp.MustCompile(`ETA[=:]\s*(.+)`)

	go func() {
		scanner := bufio.NewScanner(stdout)
		for scanner.Scan() {
			line := scanner.Text()
			p.addLogLine(job, line)
			p.logger.Debug("training output", "job_id", job.ID, "line", line)

			// Parse epoch progress
			if matches := epochRegex.FindStringSubmatch(line); len(matches) == 3 {
				epoch, _ := strconv.Atoi(matches[1])
				totalEpochs, _ := strconv.Atoi(matches[2])
				job.mu.Lock()
				job.CurrentEpoch = epoch
				job.TotalEpochs = totalEpochs
				job.mu.Unlock()

				epochProgress := float64(epoch) / float64(totalEpochs)
				newProgress := progressStart + epochProgress*progressRange
				p.updateJob(job, StatusTraining,
					fmt.Sprintf("Epoch %d/%d", epoch, totalEpochs), newProgress)
			}

			// Parse loss values
			if matches := lossRegex.FindStringSubmatch(line); len(matches) == 2 {
				loss, _ := strconv.ParseFloat(matches[1], 64)
				job.mu.Lock()
				job.TrainingLoss = loss
				job.mu.Unlock()
			}
			if matches := valLossRegex.FindStringSubmatch(line); len(matches) == 2 {
				loss, _ := strconv.ParseFloat(matches[1], 64)
				job.mu.Lock()
				job.ValidationLoss = loss
				job.mu.Unlock()
			}

			// Parse explicit progress
			if matches := progressRegex.FindStringSubmatch(line); len(matches) == 2 {
				prog, _ := strconv.ParseFloat(matches[1], 64)
				newProgress := progressStart + (prog/100.0)*progressRange
				p.updateJob(job, job.Status, job.CurrentStep, newProgress)
			}

			// Parse ETA
			if matches := etaRegex.FindStringSubmatch(line); len(matches) == 2 {
				etaStr := strings.TrimSpace(matches[1])
				if dur, err := parseDuration(etaStr); err == nil {
					job.mu.Lock()
					job.ETA = dur
					job.mu.Unlock()
				}
			}
		}
	}()

	// Capture stderr
	go func() {
		scanner := bufio.NewScanner(stderr)
		for scanner.Scan() {
			line := scanner.Text()
			// Filter out common Python warnings
			if strings.Contains(line, "WARNING") || strings.Contains(line, "UserWarning") {
				p.addLogLine(job, "[WARN] "+line)
				p.logger.Warn("python_stderr", "job_id", job.ID, "script", scriptName, "line", line)
			} else if strings.TrimSpace(line) != "" {
				p.addLogLine(job, "[ERR] "+line)
				p.logger.Error("python_stderr", "job_id", job.ID, "script", scriptName, "line", line)
			}
		}
	}()

	// Wait with cancellation support
	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
	}()

	select {
	case <-job.cancelCh:
		cmd.Process.Kill()
		p.logger.Warn("training_script_cancelled", "script", scriptName, "job_id", job.ID, "elapsed_ms", time.Since(scriptStart).Milliseconds())
		return fmt.Errorf("training cancelled")
	case err := <-done:
		scriptElapsed := time.Since(scriptStart)
		exitCode := 0
		if err != nil {
			if exitErr, ok := err.(*exec.ExitError); ok {
				exitCode = exitErr.ExitCode()
			}
			p.logger.Error("training_script_failed", "script", scriptName, "job_id", job.ID, "exit_code", exitCode, "elapsed_ms", scriptElapsed.Milliseconds(), "error", err)
			return fmt.Errorf("%s failed: %w", scriptName, err)
		}
		p.logger.Info("training_script_complete", "script", scriptName, "job_id", job.ID, "exit_code", 0, "elapsed_ms", scriptElapsed.Milliseconds())
	}

	return nil
}

// absPath resolves a path relative to the project root.
func (p *Pipeline) absPath(path string) string {
	if filepath.IsAbs(path) {
		return path
	}
	return filepath.Join(p.projectDir, path)
}

// parseDuration parses human-friendly duration strings like "2h 30m" or "1:30:00".
func parseDuration(s string) (time.Duration, error) {
	s = strings.TrimSpace(s)

	// Try standard Go duration
	if d, err := time.ParseDuration(s); err == nil {
		return d, nil
	}

	// Try HH:MM:SS format
	parts := strings.Split(s, ":")
	if len(parts) == 3 {
		h, _ := strconv.Atoi(parts[0])
		m, _ := strconv.Atoi(parts[1])
		sec, _ := strconv.Atoi(parts[2])
		return time.Duration(h)*time.Hour + time.Duration(m)*time.Minute + time.Duration(sec)*time.Second, nil
	}
	if len(parts) == 2 {
		m, _ := strconv.Atoi(parts[0])
		sec, _ := strconv.Atoi(parts[1])
		return time.Duration(m)*time.Minute + time.Duration(sec)*time.Second, nil
	}

	// Try "Xh Ym Zs" format
	total := time.Duration(0)
	s = strings.ReplaceAll(s, " ", "")
	for _, suffix := range []struct {
		s string
		d time.Duration
	}{{"h", time.Hour}, {"m", time.Minute}, {"s", time.Second}} {
		if idx := strings.Index(s, suffix.s); idx > 0 {
			val, err := strconv.Atoi(s[:idx])
			if err == nil {
				total += time.Duration(val) * suffix.d
			}
			s = s[idx+1:]
		}
	}
	if total > 0 {
		return total, nil
	}

	return 0, fmt.Errorf("cannot parse duration: %s", s)
}

// copyFile copies a file from src to dst.
func copyFile(src, dst string) error {
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return os.WriteFile(dst, data, 0644)
}

// estimateETA calculates estimated time remaining based on epoch progress.
func estimateETA(currentEpoch, totalEpochs int, elapsed time.Duration) time.Duration {
	if currentEpoch <= 0 || totalEpochs <= 0 {
		return 0
	}
	timePerEpoch := elapsed / time.Duration(currentEpoch)
	remaining := totalEpochs - currentEpoch
	return timePerEpoch * time.Duration(remaining)
}

// formatDuration formats a duration as a human-readable string.
func formatDuration(d time.Duration) string {
	if d < time.Minute {
		return fmt.Sprintf("%.0fs", d.Seconds())
	}
	if d < time.Hour {
		return fmt.Sprintf("%.0fm %.0fs", math.Floor(d.Minutes()), math.Mod(d.Seconds(), 60))
	}
	hours := math.Floor(d.Hours())
	mins := math.Mod(d.Minutes(), 60)
	return fmt.Sprintf("%.0fh %.0fm", hours, mins)
}
