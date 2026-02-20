# TTS-Engine v2 Implementation — Session Progress Tracker

> This file tracks progress across 3 implementation sessions.
> Each session builds on the previous one. On "Continue", read this file first.

## 3-Session Division Strategy

### Session 1: Foundation & Core Architecture (Phases 1, 2, 8-partial)
**Focus:** All core Go infrastructure — backend interface, all 4 backend implementations,
language router, pace controller, text preprocessor, transliterator, model manager,
model cache, device manager, worker pool, chunked synthesizer, request logger,
engine.go refactor, handler/route/config updates, models/registry.json.

**Files to CREATE (15):**
- `internal/tts/backend.go` — TTSBackend interface, VoiceInfo, SynthesisProgress structs
- `internal/tts/backend_piper.go` — Piper backend (subprocess)
- `internal/tts/backend_indic.go` — AI4Bharat backend (Python subprocess)
- `internal/tts/backend_mms.go` — MMS-TTS backend (Python subprocess)
- `internal/tts/backend_espeak.go` — eSpeak-ng fallback backend
- `internal/tts/language_router.go` — Language → backend routing
- `internal/tts/pace_controller.go` — Speed normalization
- `internal/tts/text_preprocessor.go` — Script detection + normalization
- `internal/tts/transliterator.go` — Python subprocess wrapper for transliteration
- `internal/tts/model_manager.go` — Model registry + auto-download + cache
- `internal/tts/model_cache.go` — LRU model cache with memory budgets
- `internal/tts/device_manager.go` — GPU detection + compute device management
- `internal/tts/worker_pool.go` — Auto-scaling worker pool
- `internal/tts/chunked_synthesizer.go` — Chunk-based processing with progress
- `internal/logging/request_logger.go` — Structured request/response logging
- `internal/server/handlers_models.go` — Model download/management API
- `models/registry.json` — Model registry with all download URLs

**Files to MODIFY (4):**
- `internal/tts/engine.go` — Use multi-backend routing, remove fake fallbacks
- `internal/server/handlers_tts.go` — Add speed param, transliteration, new voice listing
- `internal/server/routes.go` — New routes for models, languages, transliterate
- `internal/config/config.go` — Add backend configs, enhanced logging, resource configs

### Session 2: Python Scripts, Training Pipeline & Transliteration (Phases 3, 4, 5, 6)
**Focus:** All Python scripts for TTS inference, transliteration, training, ONNX export.
Update Go training pipeline/trainer to use new scripts.

**Files to CREATE (8):**
- `scripts/transliterate.py`
- `scripts/indic_tts.py`
- `scripts/mms_tts.py`
- `scripts/export_indic_onnx.py`
- `scripts/setup_environment.py`
- `scripts/training/train_piper.py`
- `scripts/training/train_coqui.py`
- `scripts/training/validate.py`

**Files to REWRITE (2):**
- `scripts/training/prepare_dataset.py`
- `scripts/training/export_onnx.py`

**Files to MODIFY (3):**
- `scripts/requirements.txt`
- `internal/training/pipeline.go`
- `internal/training/trainer.go`

### Session 3: UI, Config, Testing & Documentation (Phases 7, 8-remaining, 9)
**Focus:** Web UI overhaul, config.yaml update, documentation, integration testing.

**Files to MODIFY (4):**
- `web/index.html` — Pace slider, language dropdown, transliteration toggle, Model Manager tab, progress bars
- `config.yaml` — New backend sections
- `ARCHITECTURE.md` — Update for v2
- `README.md` — Update for v2

---

## Session 1 Progress

### Status: ✅ COMPLETE — All 22 tasks done, build compiles with zero errors.

| # | File | Status | Notes |
|---|------|--------|-------|
| 1 | `internal/tts/backend.go` | ✅ DONE | TTSBackend interface, BackendRequest/Result, VoiceInfo, AllLanguages() |
| 2 | `internal/tts/backend_piper.go` | ✅ DONE | PiperBackend, 20 voices, 7 languages, subprocess |
| 3 | `internal/tts/backend_indic.go` | ✅ DONE | IndicBackend, 14 voices, 7 languages, Python subprocess |
| 4 | `internal/tts/backend_mms.go` | ✅ DONE | MMSBackend, 6 voices, 3 languages, gender transform |
| 5 | `internal/tts/backend_espeak.go` | ✅ DONE | ESpeakBackend, 17 languages, WPM control, female variant |
| 6 | `internal/tts/language_router.go` | ✅ DONE | Priority routing, fallback chains, NormalizeLanguageCode() |
| 7 | `internal/tts/pace_controller.go` | ✅ DONE | 0.25-4.0x range, 6 presets, per-backend conversion |
| 8 | `internal/tts/text_preprocessor.go` | ✅ DONE | 12 scripts, DetectScript(), SplitSentences(), purna viram |
| 9 | `internal/tts/transliterator.go` | ✅ DONE | 3-tier: IndicXlit→Aksharamukha→builtin |
| 10 | `internal/tts/model_manager.go` | ✅ DONE | Registry, download, progress tracking, ScanInstalled |
| 11 | `internal/tts/model_cache.go` | ✅ DONE | LRU cache, memory budget, hit rate stats |
| 12 | `internal/tts/device_manager.go` | ✅ DONE | CPU/GPU/memory detection, resource recommendations |
| 13 | `internal/tts/worker_pool.go` | ✅ DONE | Auto-scaling, atomic counters, graceful shutdown |
| 14 | `internal/tts/chunked_synthesizer.go` | ✅ DONE | Streaming channels, progress, inter-sentence silence |
| 15 | `internal/logging/request_logger.go` | ✅ DONE | RequestLog (30+ fields), phase timing |
| 16 | `internal/server/handlers_models.go` | ✅ DONE | 9 handlers for languages/models/backends/device/pace |
| 17 | `models/registry.json` | ✅ DONE | 40 model entries across 3 backends |
| 18 | `internal/tts/engine.go` (MODIFY) | ✅ DONE | 9 new fields, initMultiBackend(), 14 bridge methods |
| 19 | `internal/server/handlers_tts.go` (MODIFY) | ✅ DONE | Speed/Transliterate/Backend fields, auto-translit, headers |
| 20 | `internal/server/routes.go` (MODIFY) | ✅ DONE | 8 new route registrations |
| 21 | `internal/config/config.go` (MODIFY) | ✅ DONE | MultilingualConfig, 4 backend configs, enhanced logging/resources |
| 22 | Build verification | ✅ DONE | `go build ./...` — zero errors |

## Session 2 Progress
### Status: ✅ COMPLETE — All 16 tasks done, build compiles with zero errors.

| # | File | Status | Notes |
|---|------|--------|-------|
| 1 | `scripts/indic_tts.py` (CREATE) | ✅ DONE | AI4Bharat inference, 7 languages, ONNX+Coqui dual paths |
| 2 | `scripts/mms_tts.py` (CREATE) | ✅ DONE | Meta MMS-TTS, 3 languages, gender transform |
| 3 | `scripts/transliterate.py` (CREATE) | ✅ DONE | 3-tier transliteration, 14 languages |
| 4 | `scripts/setup_environment.py` (CREATE) | ✅ DONE | Automated venv, 6 package groups, CPU-only PyTorch |
| 5 | `scripts/export_indic_onnx.py` (CREATE) | ✅ DONE | AI4Bharat→ONNX export, INT8 quantization |
| 6 | `scripts/training/train_piper.py` (CREATE) | ✅ DONE | Piper VITS2 fine-tuning, 7 languages |
| 7 | `scripts/training/train_coqui.py` (CREATE) | ✅ DONE | Coqui FastPitch fine-tuning, 7 Indic languages |
| 8 | `scripts/training/validate.py` (CREATE) | ✅ DONE | MCD/PESQ/STOI quality validation, composite scoring |
| 9 | `scripts/training/prepare_dataset.py` (REWRITE) | ✅ DONE | LJSpeech-format, dual backend routing, phonemization |
| 10 | `scripts/training/export_onnx.py` (REWRITE) | ✅ DONE | PyTorch→ONNX v3, INT8 quantize, voice profile bundle |
| 11 | `scripts/requirements.txt` (MODIFY) | ✅ DONE | 17 dependencies across 7 categories |
| 12 | `internal/training/pipeline.go` (MODIFY) | ✅ DONE | TrainingBackendType, Language/Backend/Quantize in JobConfig |
| 13 | `internal/training/trainer.go` (MODIFY) | ✅ DONE | Dual backend routing, validate.py integration, resolveTrainingBackend() |
| 14 | Build verification | ✅ DONE | Zero compile errors |

## Session 3 Progress
### Status: ✅ COMPLETE — All tasks done, build compiles with zero errors.

| # | File | Status | Notes |
|---|------|--------|-------|
| 1 | `web/index.html` (MODIFY) | ✅ DONE | Complete UI overhaul: 17-lang dropdowns, pace slider (0.25-4.0x), transliteration toggle, auto-backend toggle, Model Manager tab, training language/backend/quantize, backend metadata display, 17 test phrases, new JS functions (setPace, fetchModels, fetchBackends, fetchDeviceInfo, downloadModel, testAllLanguages), updated speakRealtime/speakViaConvertAndSend with speed/transliterate/backend params |
| 2 | `config.yaml` (MODIFY) | ✅ DONE | Added multilingual section (4 backends: piper/indic/mms/espeak), transliteration config, pace presets, training config (dual backend, quantize), request_logging, model_cache with LRU eviction |
| 3 | `ARCHITECTURE.md` (REWRITE) | ✅ DONE | Complete rewrite for v2: 4 backends, language router, transliterator, Python subprocess management, latency budget per backend, training pipeline, API surface table |
| 4 | `README.md` (REWRITE) | ✅ DONE | Updated for 17 languages, 4 backends, new API examples (transliterate, models, training), full language table, updated project structure, configuration reference |
| 5 | `SESSION_PROGRESS.md` (MODIFY) | ✅ DONE | Session 3 completion log |
| 6 | Build verification | ✅ DONE | `go build ./...` — zero errors |

---

## Implementation Summary

### Total Across All 3 Sessions

| Metric | Count |
|--------|-------|
| Files Created | 25 (15 Go + 8 Python + 1 JSON + 1 Markdown) |
| Files Modified | 11 (4 Go + 2 Python + 1 HTML + 1 YAML + 1 TXT + 2 MD) |
| Files Rewritten | 4 (2 Python + 2 MD) |
| Languages Supported | 17 |
| TTS Backends | 4 (Piper, AI4Bharat, MMS-TTS, eSpeak-ng) |
| API Endpoints Added | 8 new (/languages, /transliterate, /models, /backends, /device, /pace/presets, model download, model detail) |
| Build Errors | 0 (verified each session) |
