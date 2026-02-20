// Package tts — device_manager.go detects available compute devices.
// CPU-first design — GPU support is optional and detected at runtime.
// Provides resource information for worker pool sizing and model loading decisions.
package tts

import (
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"github.com/tts-engine/tts-engine/internal/logging"
)

// DeviceManager detects and manages compute resources.
type DeviceManager struct {
	info   DeviceInfo
	once   sync.Once
	logger *logging.Logger
}

// DeviceInfo contains detected hardware information.
type DeviceInfo struct {
	CPUCores        int    `json:"cpu_cores"`
	CPUThreads      int    `json:"cpu_threads"`
	TotalMemoryMB   int64  `json:"total_memory_mb"`
	AvailMemoryMB   int64  `json:"avail_memory_mb"`
	GPUAvailable    bool   `json:"gpu_available"`
	GPUName         string `json:"gpu_name,omitempty"`
	GPUMemoryMB     int64  `json:"gpu_memory_mb,omitempty"`
	CUDAVersion     string `json:"cuda_version,omitempty"`
	ONNXRuntimeGPU  bool   `json:"onnx_runtime_gpu"`
	Platform        string `json:"platform"`
	Architecture    string `json:"architecture"`
}

// ResourceRecommendation suggests optimal settings based on hardware.
type ResourceRecommendation struct {
	MaxWorkers      int   `json:"max_workers"`
	MaxConcurrent   int   `json:"max_concurrent_requests"`
	ModelCacheMB    int64 `json:"model_cache_mb"`
	UseGPU          bool  `json:"use_gpu"`
	ChunkSizeChars  int   `json:"chunk_size_chars"`
}

// NewDeviceManager creates a device manager and detects hardware.
func NewDeviceManager(logger *logging.Logger) *DeviceManager {
	dm := &DeviceManager{
		logger: logger.WithComponent("device-manager"),
	}
	dm.detect()
	return dm
}

// Info returns detected device information.
func (dm *DeviceManager) Info() DeviceInfo {
	return dm.info
}

// Recommend returns resource recommendations based on detected hardware.
func (dm *DeviceManager) Recommend() ResourceRecommendation {
	rec := ResourceRecommendation{
		UseGPU: dm.info.GPUAvailable && dm.info.GPUMemoryMB >= 2048,
	}

	// Worker count based on CPU cores
	cores := dm.info.CPUCores
	if cores <= 2 {
		rec.MaxWorkers = 1
		rec.MaxConcurrent = 2
	} else if cores <= 4 {
		rec.MaxWorkers = 2
		rec.MaxConcurrent = 4
	} else if cores <= 8 {
		rec.MaxWorkers = 4
		rec.MaxConcurrent = 8
	} else {
		rec.MaxWorkers = cores / 2
		rec.MaxConcurrent = cores
	}

	// Model cache based on available memory
	if dm.info.AvailMemoryMB > 8192 {
		rec.ModelCacheMB = 4096
	} else if dm.info.AvailMemoryMB > 4096 {
		rec.ModelCacheMB = 2048
	} else if dm.info.AvailMemoryMB > 2048 {
		rec.ModelCacheMB = 1024
	} else {
		rec.ModelCacheMB = 512
	}

	// Chunk size based on processing capacity
	if rec.UseGPU {
		rec.ChunkSizeChars = 1000
	} else if cores >= 8 {
		rec.ChunkSizeChars = 500
	} else {
		rec.ChunkSizeChars = 300
	}

	return rec
}

func (dm *DeviceManager) detect() {
	dm.once.Do(func() {
		dm.info = DeviceInfo{
			CPUCores:     runtime.NumCPU(),
			CPUThreads:   runtime.NumCPU(), // GOMAXPROCS default
			Platform:     runtime.GOOS,
			Architecture: runtime.GOARCH,
		}

		// Detect memory
		dm.detectMemory()

		// Detect GPU
		dm.detectGPU()

		dm.logger.Info("device detection complete",
			"cpu_cores", dm.info.CPUCores,
			"total_memory_mb", dm.info.TotalMemoryMB,
			"gpu_available", dm.info.GPUAvailable,
			"gpu_name", dm.info.GPUName,
			"platform", dm.info.Platform,
			"arch", dm.info.Architecture)
	})
}

func (dm *DeviceManager) detectMemory() {
	switch runtime.GOOS {
	case "windows":
		dm.detectMemoryWindows()
	case "linux":
		dm.detectMemoryLinux()
	case "darwin":
		dm.detectMemoryDarwin()
	}
}

func (dm *DeviceManager) detectMemoryWindows() {
	// Use wmic to get total physical memory
	cmd := exec.Command("wmic", "computersystem", "get", "totalphysicalmemory", "/format:value")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return
	}
	for _, line := range strings.Split(string(output), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "TotalPhysicalMemory=") {
			valStr := strings.TrimPrefix(line, "TotalPhysicalMemory=")
			val, err := strconv.ParseInt(strings.TrimSpace(valStr), 10, 64)
			if err == nil {
				dm.info.TotalMemoryMB = val / (1024 * 1024)
				dm.info.AvailMemoryMB = dm.info.TotalMemoryMB / 2 // Estimate
			}
		}
	}
}

func (dm *DeviceManager) detectMemoryLinux() {
	cmd := exec.Command("grep", "MemTotal", "/proc/meminfo")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return
	}
	line := strings.TrimSpace(string(output))
	parts := strings.Fields(line)
	if len(parts) >= 2 {
		val, err := strconv.ParseInt(parts[1], 10, 64)
		if err == nil {
			dm.info.TotalMemoryMB = val / 1024 // /proc/meminfo is in kB
		}
	}

	// Available memory
	cmd = exec.Command("grep", "MemAvailable", "/proc/meminfo")
	output, err = cmd.CombinedOutput()
	if err == nil {
		line = strings.TrimSpace(string(output))
		parts = strings.Fields(line)
		if len(parts) >= 2 {
			val, err := strconv.ParseInt(parts[1], 10, 64)
			if err == nil {
				dm.info.AvailMemoryMB = val / 1024
			}
		}
	}
}

func (dm *DeviceManager) detectMemoryDarwin() {
	cmd := exec.Command("sysctl", "-n", "hw.memsize")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return
	}
	val, err := strconv.ParseInt(strings.TrimSpace(string(output)), 10, 64)
	if err == nil {
		dm.info.TotalMemoryMB = val / (1024 * 1024)
		dm.info.AvailMemoryMB = dm.info.TotalMemoryMB / 2 // Estimate
	}
}

func (dm *DeviceManager) detectGPU() {
	// Try nvidia-smi for NVIDIA GPUs
	cmd := exec.Command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits")
	output, err := cmd.CombinedOutput()
	if err == nil {
		line := strings.TrimSpace(string(output))
		parts := strings.Split(line, ", ")
		if len(parts) >= 2 {
			dm.info.GPUAvailable = true
			dm.info.GPUName = strings.TrimSpace(parts[0])
			if mem, err := strconv.ParseInt(strings.TrimSpace(parts[1]), 10, 64); err == nil {
				dm.info.GPUMemoryMB = mem
			}
		}
	}

	// Check CUDA version
	cmd = exec.Command("nvcc", "--version")
	output, err = cmd.CombinedOutput()
	if err == nil {
		lines := strings.Split(string(output), "\n")
		for _, l := range lines {
			if strings.Contains(l, "release") {
				parts := strings.Split(l, "release ")
				if len(parts) >= 2 {
					dm.info.CUDAVersion = strings.TrimSpace(strings.Split(parts[1], ",")[0])
				}
			}
		}
	}

	// Check if ONNX Runtime GPU package is available
	dm.info.ONNXRuntimeGPU = dm.checkONNXGPU()
}

func (dm *DeviceManager) checkONNXGPU() bool {
	// Check if onnxruntime-gpu Python package is installed
	cmd := exec.Command("python", "-c", "import onnxruntime; print('gpu' if 'CUDAExecutionProvider' in onnxruntime.get_available_providers() else 'cpu')")
	output, err := cmd.CombinedOutput()
	if err == nil {
		return strings.Contains(string(output), "gpu")
	}
	return false
}
