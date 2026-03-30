// Package tts — python_helper.go provides shared Python detection utilities.
// Handles the Windows-specific issue where python3.exe in WindowsApps is a
// Microsoft Store stub that fails with exit code 9009.
package tts

import (
	"context"
	"os/exec"
	"runtime"
	"strings"
	"time"
)

// validatePython checks that a Python binary actually works by running --version.
// Returns false for Windows Store stubs (python3.exe in WindowsApps) that exit 9009.
func validatePython(pythonPath string) bool {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, pythonPath, "--version")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return false
	}
	out := strings.TrimSpace(string(output))
	return strings.HasPrefix(out, "Python ")
}

// pythonSearchOrder returns the platform-appropriate Python binary search order.
// On Windows, 'python' is preferred because 'python3' may be a Store stub.
// On Linux/macOS, 'python3' is preferred for explicit Python 3.
func pythonSearchOrder() []string {
	if runtime.GOOS == "windows" {
		return []string{"python", "python3", "python3.10", "python3.11", "python3.12"}
	}
	return []string{"python3", "python", "python3.10", "python3.11", "python3.12"}
}
