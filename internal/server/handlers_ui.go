// Package server — Debug UI handler (SoC from server.go).
package server

import (
	"net/http"
	"os"
	"path/filepath"
)

// handleDebugUI serves the web/index.html debug UI.
func (s *Server) handleDebugUI(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" && r.URL.Path != "/ui" {
		http.NotFound(w, r)
		return
	}

	searchPaths := []string{}

	if wd, err := os.Getwd(); err == nil {
		searchPaths = append(searchPaths, filepath.Join(wd, "web", "index.html"))
	}

	if exePath, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exePath)
		searchPaths = append(searchPaths,
			filepath.Join(exeDir, "web", "index.html"),
			filepath.Join(exeDir, "..", "web", "index.html"),
			filepath.Join(exeDir, "..", "..", "web", "index.html"),
		)
	}

	for _, p := range searchPaths {
		if data, err := os.ReadFile(p); err == nil {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			w.Write(data)
			return
		}
	}

	// Fallback
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Write([]byte(`<html><body style="background:#0f172a;color:#e2e8f0;font-family:sans-serif;padding:40px">
<h1>TTS Engine</h1><p>Debug UI (web/index.html) not found. API endpoints:</p>
<ul><li><a href="/health">/health</a></li><li><a href="/v1/status">/v1/status</a></li>
<li><a href="/v1/voices">/v1/voices</a></li><li>POST /v1/synthesize</li></ul></body></html>`))
}
