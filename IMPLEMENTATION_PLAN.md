# TTS-Engine v2: Indian Multilingual TTS — Complete Architecture & Implementation Plan

> **Date**: February 17, 2026  
> **Scope**: Full redesign of TTS-Engine for production Indian multilingual TTS with CPU-first design  
> **Constraint**: No GPU available. Quality over speed. Cross-platform (Windows, Linux, macOS).  
> **Principle**: We can trade time but CANNOT trade quality in any case.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Current State Analysis — What's Broken](#2-current-state-analysis)
3. [Target Language Matrix](#3-target-language-matrix)
4. [Architecture Overview](#4-architecture-overview)
5. [Backend Design: Multi-Engine TTS](#5-backend-design)
6. [Transliteration Layer (Romanized Input)](#6-transliteration-layer)
7. [Pace/Speed Control System](#7-pace-speed-control)
8. [Training Pipeline Redesign](#8-training-pipeline-redesign)
9. [Voice Model Management & Auto-Download](#9-voice-model-management)
10. [API Changes](#10-api-changes)
11. [UI Changes](#11-ui-changes)
12. [File Structure & Module Layout](#12-file-structure)
13. [Comprehensive Logging & Observability](#13-comprehensive-logging)
14. [Production Readiness](#14-production-readiness)
15. [Scalability & Future-Readiness](#15-scalability)
16. [Chunk-Based Processing & Progress Reporting](#16-chunk-based-processing)
17. [Implementation Phases & Order](#17-implementation-phases)
18. [Detailed Task Breakdown](#18-detailed-task-breakdown)
19. [Model Download URLs & Sizes](#19-model-download-urls)
20. [Risk Analysis & Mitigations](#20-risk-analysis)

---

## 1. Executive Summary

### What We're Building

A **single-source Indian multilingual TTS platform** that:
- Supports **17+ languages** with real, high-quality voice models (not cross-language hacks)
- Provides **Indian-accented English** (en_IN) — dedicated voices that sound natural for Indian English speakers
- Guarantees **both male and female voices** for every supported language
- Handles **Romanized text input** (e.g., "namaste kaise ho" → produces Hindi speech)
- Gives users **full pace/speed control** (0.25x to 4.0x)
- Provides **proper British English** alongside American English
- Enables **real custom voice training** (VITS fine-tuning, not spectral parameter matching)
- Runs **entirely on CPU** — from a 2-core laptop to a 32-core server
- Works **offline** (no cloud dependencies for inference)
- Runs on **any platform**: Windows, Ubuntu, Debian, macOS, Docker

### Core Decision: Multi-Backend TTS Architecture

Instead of forcing everything through Piper (which only supports 5 Indian languages), we adopt a **multi-backend architecture**:

| Backend | Languages | Quality | CPU Speed | Model Source |
|---------|-----------|---------|-----------|--------------|
| **Piper** (VITS2/ONNX) | English US/GB/IN, Hindi, Telugu, Nepali, Malayalam | ★★★★★ Excellent | ~30ms/sentence | rhasspy/piper-voices |
| **Coqui/AI4Bharat** (FastPitch+HiFi-GAN → ONNX) | Marathi, Bengali, Gujarati, Tamil, Kannada, Assamese, Odia | ★★★★☆ Very Good | ~200ms/sentence | AI4Bharat checkpoints |
| **MMS-TTS** (VITS → ONNX) | Punjabi, Urdu, Sanskrit, + 1000 others | ★★★☆☆ Good | ~150ms/sentence | facebook/mms-tts-* |
| **eSpeak-ng** (Formant) | All languages (fallback) | ★★☆☆☆ Robotic | <5ms/sentence | Built-in |

### What We Keep vs. What We Rebuild

| Component | Decision | Rationale |
|-----------|----------|-----------|
| Go server (gRPC, WS, REST, RTP) | **KEEP** | Solid, well-architected |
| Audio pipeline (resampling, μ-law, ring buffer) | **KEEP** | High performance, correct |
| Web UI | **KEEP + ENHANCE** | Add language controls, pace slider, transliteration toggle |
| Piper TTS integration | **KEEP + EXTEND** | Add en_GB + ml_IN models |
| Voice profile system | **KEEP** | Works well |
| Training pipeline (`train_vits.py`) | **REBUILD** | Current system is spectral matching, not real training |
| Language routing | **REBUILD** | Remove fake cross-language fallbacks, add real backend routing |
| `tts_synthesize.py` (edge-tts) | **REMOVE** | Cloud dependency, replaced by offline backends |
| Text preprocessing | **REBUILD** | Add transliteration, proper G2P per language |

### Programming Language

**Keep Go** as the primary runtime. The TTS inference backends (AI4Bharat, MMS) run as:
- **ONNX models** via the same ONNX Runtime path Piper uses, OR
- **Python subprocess** (same pattern as current Piper binary invocation)

Go orchestrates, Python does ML when needed. No language change required.

---

## 2. Current State Analysis

### Critical Problems Identified

#### Problem 1: 7 of 11 claimed languages produce garbage output
The current `voiceForLanguage` map routes Bengali to Hindi model, Tamil to Telugu model, Marathi to Hindi model, etc. **These produce completely unintelligible output** because Piper models are phoneme-specific — a Hindi phonemizer cannot produce meaningful Bengali speech.

```
Current:  "bn" → hi_IN-pratham-medium  → Hindi sounds, NOT Bengali  ❌
Current:  "ta" → te_IN-maya-medium     → Telugu sounds, NOT Tamil   ❌
Current:  "mr" → hi_IN-pratham-medium  → Hindi sounds, NOT Marathi  ❌
Current:  "gu" → hi_IN-pratham-medium  → Hindi sounds, NOT Gujarati ❌
Current:  "pa" → hi_IN-pratham-medium  → Hindi sounds, NOT Punjabi  ❌
```

#### Problem 2: No British English support
Only `en_US-lessac-medium` and `en_US-ryan-medium` exist. Piper has 8+ en_GB voices available for download.

#### Problem 3: No pace adjustment UI
The backend supports `length_scale` and `EmotionParams.Speed` but:
- The UI has no speed slider
- The API doesn't document the speed parameter clearly
- There's no validation or user-friendly range

#### Problem 4: Romanized input not handled
If user types "namaste kaise ho" (Romanized Hindi), the system sends it directly to Piper which interprets it as English and produces English-accented gibberish. Need transliteration before TTS.

#### Problem 5: Training is misleadingly named
`train_vits.py` does NOT train VITS. It performs spectral parameter matching (~170 parameters). This produces voice profiles that slightly modify Piper's output audio post-hoc. Actual voice similarity is minimal.

#### Problem 6: No Marathi, Gujarati, Punjabi, Sanskrit, Urdu models exist anywhere in the project
These languages are listed in the UI but have zero real support.

---

## 3. Target Language Matrix

### Languages We Will Support (with real models)

| # | Language | Script | ISO Code | Backend | Model Source | Voices (M/F) | Quality Target |
|---|----------|--------|----------|---------|--------------|---------------|----------------|
| 1 | **English (US)** | Latin | en_US | Piper | rhasspy/piper-voices | 10+ M/F | ★★★★★ |
| 2 | **English (GB)** | Latin | en_GB | Piper | rhasspy/piper-voices | 6+ M/F | ★★★★★ |
| 3 | **English (Indian)** | Latin | en_IN | Piper + AI4Bharat | Piper en_US-kusal + AI4Bharat English-Indian | 2+ M/F | ★★★★★ |
| 4 | **Hindi** | Devanagari | hi_IN | Piper | rhasspy/piper-voices | 3 (2M + 1F) | ★★★★★ |
| 5 | **Telugu** | Telugu | te_IN | Piper | rhasspy/piper-voices | 2 (1M + 1F) | ★★★★★ |
| 6 | **Malayalam** | Malayalam | ml_IN | Piper | rhasspy/piper-voices | 2 (1M + 1F) | ★★★★★ |
| 7 | **Nepali** | Devanagari | ne_NP | Piper | rhasspy/piper-voices | 2 (M+F) | ★★★★☆ |
| 8 | **Marathi** | Devanagari | mr_IN | AI4Bharat ONNX | AI4Bharat checkpoints | 2 (1M + 1F) | ★★★★☆ |
| 9 | **Bengali** | Bengali | bn_IN | AI4Bharat ONNX | AI4Bharat checkpoints | 2 (1M + 1F) | ★★★★☆ |
| 10 | **Gujarati** | Gujarati | gu_IN | AI4Bharat ONNX | AI4Bharat checkpoints | 2 (1M + 1F) | ★★★★☆ |
| 11 | **Tamil** | Tamil | ta_IN | AI4Bharat ONNX | AI4Bharat checkpoints | 2 (1M + 1F) | ★★★★☆ |
| 12 | **Kannada** | Kannada | kn_IN | AI4Bharat ONNX | AI4Bharat checkpoints | 2 (1M + 1F) | ★★★★☆ |
| 13 | **Punjabi** | Gurmukhi | pa_IN | MMS-TTS ONNX + Voice Cloning | facebook/mms-tts-pan + opposite gender clone | 2 (1M + 1F) | ★★★☆☆ |
| 14 | **Urdu** | Nastaliq | ur_PK | MMS-TTS ONNX + Voice Cloning | facebook/mms-tts-urd + opposite gender clone | 2 (1M + 1F) | ★★★☆☆ |
| 15 | **Sanskrit** | Devanagari | sa_IN | MMS-TTS ONNX + Voice Cloning | facebook/mms-tts-san + opposite gender clone | 2 (1M + 1F) | ★★★☆☆ |
| 16 | **Assamese** | Assamese | as_IN | AI4Bharat ONNX | AI4Bharat checkpoints | 2 (1M + 1F) | ★★★★☆ |
| 17 | **Odia** | Odia | or_IN | AI4Bharat ONNX | AI4Bharat checkpoints | 2 (1M + 1F) | ★★★★☆ |

### Voice Gender Coverage Guarantee

**Every language MUST have at least one male AND one female voice.** Strategy per backend:

| Backend | Gender Coverage Strategy |
|---------|-------------------------|
| **Piper** | Already has M/F for en_US, en_GB, hi_IN, te_IN, ml_IN. For en_IN: use en_US-kusal (Indian accent male) + train/clone female variant |
| **AI4Bharat** | AI4Bharat provides M/F pairs for all 7 languages |
| **MMS-TTS** | MMS models are single-speaker. To provide M/F: (1) Use pitch-shifted voice transform for opposite gender, (2) Fine-tune second voice via voice cloning from reference audio, (3) Search for additional MMS models or community models |
| **eSpeak-ng** | Supports -v parameter for male/female variants natively |

**MMS gender gap solution (Punjabi, Urdu, Sanskrit):**
1. **Primary**: Use the native MMS model as-is (typically male)
2. **Secondary**: Apply voice transformation (pitch shift +40-60%, formant preservation) for female variant — immediate, no training needed
3. **Long-term**: Fine-tune a female variant via Coqui TTS voice cloning with female reference audio in that language
4. The voice transform approach preserves intelligibility while producing a distinctly different-gendered voice

### Romanized Input Support

Every Indian language above will accept **both native script AND Romanized (Latin) input**:

```
Input: "namaste kaise ho"     + language: "hi" → "नमस्ते कैसे हो" → Hindi TTS
Input: "namaskar kasa aahes"  + language: "mr" → "नमस्कार कसा आहेस" → Marathi TTS
Input: "kem cho"              + language: "gu" → "કેમ છો" → Gujarati TTS
Input: "sat sri akal"         + language: "pa" → "ਸਤ ਸ੍ਰੀ ਅਕਾਲ" → Punjabi TTS
Input: "adab arz hai"         + language: "ur" → "آداب عرض ہے" → Urdu TTS
```

---

## 4. Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           TTS-Engine v2                                      │
│                                                                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐                │
│  │ gRPC     │  │WebSocket │  │ REST/    │  │ CLI          │                │
│  │ Server   │  │ Server   │  │ HTTP     │  │ (voicectl)   │                │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘                │
│       └──────────────┴─────────────┴───────────────┘                         │
│                          │                                                   │
│                  ┌───────▼────────┐                                          │
│                  │  Request Router │                                          │
│                  │  + Auth + Rate  │                                          │
│                  └───────┬────────┘                                          │
│                          │                                                   │
│              ┌───────────▼───────────┐                                       │
│              │  TEXT PREPROCESSING   │  ◄─── NEW: Complete rewrite           │
│              │                       │                                       │
│              │  1. Script Detection  │  Detect if input is Latin/Devanagari/ │
│              │                       │  Bengali/Tamil/Telugu/etc.            │
│              │  2. Transliteration   │  Latin → Native script (if needed)    │
│              │     (Aksharamukha)    │  "namaste" → "नमस्ते"                │
│              │                       │                                       │
│              │  3. Text Normalization│  Numbers, abbreviations, dates        │
│              │                       │                                       │
│              │  4. Sentence Splitting│  Language-aware (।, |, ., etc.)      │
│              └───────────┬───────────┘                                       │
│                          │                                                   │
│              ┌───────────▼───────────┐                                       │
│              │  LANGUAGE ROUTER      │  ◄─── NEW: Intelligent routing        │
│              │                       │                                       │
│              │  Maps language code   │                                       │
│              │  to best backend:     │                                       │
│              │                       │                                       │
│              │  en_US,en_GB,en_IN,  │                                       │
│              │  hi,te,ml,ne → Piper │                                       │
│              │                       │                                       │
│              │  mr,bn,gu,ta,kn,      │                                       │
│              │  as,or → AI4Bharat    │                                       │
│              │                       │                                       │
│              │  pa,ur,sa → MMS       │                                       │
│              │                       │                                       │
│              │  * → eSpeak fallback  │                                       │
│              └──────┬──────┬─────┬───┘                                       │
│                     │      │     │                                            │
│         ┌───────────┘      │     └───────────┐                               │
│         │                  │                  │                               │
│  ┌──────▼──────┐  ┌───────▼───────┐  ┌──────▼──────┐                       │
│  │ PIPER       │  │  AI4BHARAT    │  │  MMS-TTS    │                       │
│  │ Backend     │  │  Backend      │  │  Backend    │                       │
│  │             │  │               │  │             │                       │
│  │ piper.exe   │  │ Python TTS    │  │ Python TTS  │                       │
│  │ binary      │  │ subprocess    │  │ subprocess  │                       │
│  │             │  │               │  │             │                       │
│  │ ONNX Models:│  │ ONNX Models:  │  │ ONNX Models:│                       │
│  │ en_US (10+) │  │ mr_IN (2)     │  │ pa_IN (1)   │                       │
│  │ en_GB (6+)  │  │ bn_IN (2)     │  │ ur_PK (1)   │                       │
│  │ hi_IN (3)   │  │ gu_IN (2)     │  │ sa_IN (1)   │                       │
│  │ te_IN (2)   │  │ ta_IN (2)     │  │             │                       │
│  │ ml_IN (2)   │  │ kn_IN (2)     │  │ Uses VITS   │                       │
│  │ ne_NP (2)   │  │ as_IN (2)     │  │ arch via    │                       │
│  │             │  │ or_IN (2)     │  │ ONNX        │                       │
│  │ Pace:       │  │               │  │ Runtime     │                       │
│  │ --length_   │  │ Pace:         │  │             │                       │
│  │ scale param │  │ speed param   │  │ Pace:       │                       │
│  └──────┬──────┘  └───────┬───────┘  │ length_     │                       │
│         │                 │          │ scale param  │                       │
│         │                 │          └──────┬──────┘                        │
│         └─────────────────┴─────────────────┘                               │
│                          │                                                   │
│              ┌───────────▼───────────┐                                       │
│              │  PACE CONTROLLER      │  ◄─── NEW                            │
│              │                       │                                       │
│              │  Input: speed (0.25x  │                                       │
│              │  to 4.0x)             │                                       │
│              │                       │                                       │
│              │  Converts to backend- │                                       │
│              │  specific parameter:  │                                       │
│              │  Piper: length_scale  │                                       │
│              │  Coqui: speed param   │                                       │
│              │  MMS: length_scale    │                                       │
│              │  + Post-process time  │                                       │
│              │  stretch if needed    │                                       │
│              └───────────┬───────────┘                                       │
│                          │                                                   │
│              ┌───────────▼───────────┐                                       │
│              │  AUDIO PIPELINE       │  (existing, enhanced)                 │
│              │  Ring buffer, resample│                                       │
│              │  μ-law, normalize     │                                       │
│              └───────────┬───────────┘                                       │
│                          │                                                   │
│         ┌────────────────┼────────────────┐                                  │
│         │                │                │                                   │
│  ┌──────▼──────┐  ┌─────▼──────┐  ┌─────▼──────┐                           │
│  │ RTP/PCMU    │  │ WAV/PCM    │  │ File       │                           │
│  │ Streaming   │  │ Streaming  │  │ Output     │                           │
│  └─────────────┘  └────────────┘  └────────────┘                           │
│                                                                              │
│  ┌───────────────────────────────────────────────────────────────────┐       │
│  │ TRAINING PIPELINE (v2)                              ◄─── REBUILT │       │
│  │                                                                   │       │
│  │  Option A: Piper Fine-tuning (for Piper-backend languages)       │       │
│  │   - Real VITS fine-tuning via piper-training scripts             │       │
│  │   - Produces .onnx model directly usable with Piper              │       │
│  │   - CPU: 24-72 hours for basic fine-tuning                       │       │
│  │                                                                   │       │
│  │  Option B: Coqui TTS Fine-tuning (for AI4Bharat languages)      │       │
│  │   - FastPitch or VITS fine-tuning                                │       │
│  │   - Export to ONNX after training                                │       │
│  │   - CPU: 12-48 hours                                            │       │
│  │                                                                   │       │
│  │  Pipeline: Audio upload → Preprocess → Phonemize → Train →      │       │
│  │            Export ONNX → Validate → Register                      │       │
│  └───────────────────────────────────────────────────────────────────┘       │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Backend Design: Multi-Engine TTS

### 5.1 Backend Interface

Every TTS backend implements a common Go interface:

```go
// TTSBackend defines the contract for all TTS backends.
type TTSBackend interface {
    // Name returns the backend identifier (e.g., "piper", "ai4bharat", "mms")
    Name() string
    
    // SupportedLanguages returns the list of language codes this backend handles.
    SupportedLanguages() []string
    
    // Synthesize generates audio from text. Speed is 0.25-4.0 (1.0 = normal).
    Synthesize(text string, language string, voiceID string, speed float64) ([]float32, int, error)
    
    // ListVoices returns available voices for a language.
    ListVoices(language string) []VoiceInfo
    
    // IsAvailable checks if the backend is properly installed and ready.
    IsAvailable() bool
    
    // Close releases resources.
    Close() error
}

type VoiceInfo struct {
    ID       string   // e.g., "en_GB-alba-medium"
    Name     string   // e.g., "Alba"
    Language string   // e.g., "en_GB"
    Gender   string   // "male", "female", "neutral"
    Backend  string   // "piper", "ai4bharat", "mms", "espeak"
    Quality  string   // "high", "medium", "low"
    Offline  bool     // always true for our system
}
```

### 5.2 Backend: Piper (existing, enhanced)

**How it works (current):** Go calls `piper.exe` binary with stdin text and `--output_file`.

**Changes needed:**
1. Download and register en_GB voices (alba, cori, jenny_dioco, northern_english_male, alan, vctk, semaine)
2. Download and register ml_IN voices (arjun, meera)
3. Add proper `--length_scale` mapping from speed parameter
4. Update `voiceForLanguage` map to ONLY include languages Piper actually supports
5. Remove all cross-language fallback entries (bn→hi, ta→te, etc.)

**Voice mapping (new, accurate):**
```go
var piperVoiceMap = map[string][]string{
    "en_US": {"en_US-lessac-medium", "en_US-ryan-medium", "en_US-amy-medium", "en_US-joe-medium"},
    "en_GB": {"en_GB-alba-medium", "en_GB-cori-medium", "en_GB-jenny_dioco-medium", 
              "en_GB-northern_english_male-medium", "en_GB-alan-medium", "en_GB-semaine-medium"},
    "en_IN": {"en_IN-kusal-medium", "en_IN-female-medium"},  // Indian English accent
    "hi_IN": {"hi_IN-pratham-medium", "hi_IN-priyamvada-medium", "hi_IN-rohan-medium"},
    "te_IN": {"te_IN-maya-medium", "te_IN-venkatesh-medium"},
    "ml_IN": {"ml_IN-arjun-medium", "ml_IN-meera-medium"},
    "ne_NP": {"ne_NP-google-medium", "ne_NP-chitwan-medium"},
}
```

**Speed → length_scale conversion:**
```
User speed 0.25x → length_scale = 4.0  (very slow)
User speed 0.5x  → length_scale = 2.0  (slow)
User speed 0.75x → length_scale = 1.33 (slightly slow)
User speed 1.0x  → length_scale = 1.0  (normal)
User speed 1.5x  → length_scale = 0.67 (fast)
User speed 2.0x  → length_scale = 0.5  (very fast)
User speed 4.0x  → length_scale = 0.25 (maximum speed)

Formula: length_scale = 1.0 / speed
```

### 5.3 Backend: AI4Bharat (new)

**Purpose:** High-quality TTS for Marathi, Bengali, Gujarati, Tamil, Kannada, Assamese, Odia.

**How it works:**
1. AI4Bharat has trained FastPitch + HiFi-GAN models for these languages (published at [GitHub releases](https://github.com/AI4Bharat/Indic-TTS/releases/tag/v1-checkpoints-release))
2. We create a Python inference script (`scripts/indic_tts.py`) that:
   - Loads the FastPitch model + HiFi-GAN vocoder
   - Accepts text + language + speed
   - Outputs WAV file
3. Go calls this script as a subprocess (same pattern as Piper)
4. For production optimization, we **export models to ONNX** and run via ONNX Runtime

**Python inference script design (`scripts/indic_tts.py`):**
```python
#!/usr/bin/env python3
"""AI4Bharat Indic-TTS inference script.

Usage:
    echo "नमस्कार" | python indic_tts.py --language mr --output output.wav --speed 1.0
    echo "নমস্কার" | python indic_tts.py --language bn --output output.wav --speed 0.8
"""
import sys, argparse, json, os
import numpy as np

def synthesize(text, language, voice_id, speed, output_path, model_dir):
    """
    Uses Coqui TTS library to load AI4Bharat checkpoints and run inference.
    Falls back to MMS-TTS ONNX if Coqui models not available.
    """
    try:
        from TTS.api import TTS
        # Load language-specific model
        model_path = os.path.join(model_dir, language, "fastpitch", "best_model.pth")
        config_path = os.path.join(model_dir, language, "config.json")
        vocoder_path = os.path.join(model_dir, language, "hifigan", "best_model.pth")
        vocoder_config = os.path.join(model_dir, language, "hifigan", "config.json")
        
        tts = TTS(model_path=model_path, config_path=config_path,
                   vocoder_path=vocoder_path, vocoder_config_path=vocoder_config)
        tts.tts_to_file(text=text, file_path=output_path, speed=speed)
    except Exception as e:
        # Fallback: use ONNX model if available
        synthesize_onnx(text, language, speed, output_path, model_dir)
```

**ONNX Export Strategy (preferred for CPU performance):**

Rather than running PyTorch at inference time, we pre-export all models to ONNX:

```
For each language (mr, bn, gu, ta, kn, as, or):
  1. Load PyTorch FastPitch checkpoint
  2. Export to ONNX: fastpitch_{lang}.onnx
  3. Load PyTorch HiFi-GAN checkpoint  
  4. Export to ONNX: hifigan_{lang}.onnx
  5. Store in models/indic/ directory
  6. At inference: text → phonemes (espeak) → FastPitch ONNX → mel → HiFi-GAN ONNX → audio
```

**Why ONNX export is preferred:**
- No PyTorch dependency at inference time
- ONNX Runtime CPU is 2-5x faster than PyTorch CPU
- Same inference pattern as Piper (which already uses ONNX)
- Smaller deployment footprint

**Script for ONNX export (`scripts/export_indic_onnx.py`):**
```python
"""Export AI4Bharat FastPitch + HiFi-GAN models to ONNX format."""
# For each language:
#   1. Load FastPitch model → torch.onnx.export → fastpitch_{lang}.onnx
#   2. Load HiFi-GAN model → torch.onnx.export → hifigan_{lang}.onnx
#   3. Save phoneme vocabulary + config alongside
```

### 5.4 Backend: MMS-TTS (new)

**Purpose:** Coverage for Punjabi, Urdu, Sanskrit (languages without Piper or AI4Bharat models).

**How it works:**
1. Meta's MMS-TTS provides VITS models for 1100+ languages including all Indian languages
2. Models are available on HuggingFace: `facebook/mms-tts-pan`, `facebook/mms-tts-urd`, `facebook/mms-tts-san`
3. These are VITS architecture (same as Piper internally) → can be exported to ONNX
4. We create a Python script that either:
   - Uses transformers library to run inference, OR
   - Loads pre-exported ONNX model

**Python inference script (`scripts/mms_tts.py`):**
```python
#!/usr/bin/env python3
"""MMS-TTS inference for Punjabi, Urdu, Sanskrit.

Usage:
    echo "ਸਤ ਸ੍ਰੀ ਅਕਾਲ" | python mms_tts.py --language pa --output output.wav --speed 1.0
"""
from transformers import VitsModel, AutoTokenizer
import torch, soundfile as sf, sys, argparse

MODEL_MAP = {
    "pa": "facebook/mms-tts-pan",  # Punjabi
    "ur": "facebook/mms-tts-urd",  # Urdu
    "sa": "facebook/mms-tts-san",  # Sanskrit
}

def synthesize(text, language, speed, output_path):
    model_name = MODEL_MAP[language]
    model = VitsModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs, speaking_rate=speed)
    
    waveform = output.waveform[0].numpy()
    sf.write(output_path, waveform, model.config.sampling_rate)
```

**ONNX Export for MMS (for production):**
```python
# Export VITS model to ONNX
torch.onnx.export(model, inputs, "mms_tts_pan.onnx", 
                   input_names=["input_ids"],
                   output_names=["waveform"],
                   dynamic_axes={"input_ids": {1: "seq_len"}, "waveform": {1: "audio_len"}})
```

### 5.5 Backend: eSpeak-ng (existing, kept as fallback)

**No changes needed.** Already loaded as fallback model. Used when:
- No real model available for requested language
- Primary backend fails
- Ultra-low-latency mode requested (formant = <5ms)

### 5.6 Language Router Logic

```go
// LanguageRouter selects the best backend for a given language.
type LanguageRouter struct {
    backends map[string]TTSBackend // "piper", "ai4bharat", "mms", "espeak"
}

func (r *LanguageRouter) Route(language string) (TTSBackend, string) {
    // Normalize language code
    lang := normalizeLanguageCode(language) // "hi" → "hi_IN", "en" → "en_US"
    
    // Priority order: Piper > AI4Bharat > MMS > eSpeak
    backendOrder := languageBackendMap[lang]
    for _, backendName := range backendOrder {
        if backend, ok := r.backends[backendName]; ok && backend.IsAvailable() {
            return backend, lang
        }
    }
    
    // Ultimate fallback
    return r.backends["espeak"], lang
}

var languageBackendMap = map[string][]string{
    "en_US": {"piper"},
    "en_GB": {"piper"},
    "en_IN": {"piper", "ai4bharat"},  // Indian-accented English
    "hi_IN": {"piper"},
    "te_IN": {"piper"},
    "ml_IN": {"piper"},
    "ne_NP": {"piper"},
    "mr_IN": {"ai4bharat", "mms", "espeak"},
    "bn_IN": {"ai4bharat", "mms", "espeak"},
    "gu_IN": {"ai4bharat", "mms", "espeak"},
    "ta_IN": {"ai4bharat", "mms", "espeak"},
    "kn_IN": {"ai4bharat", "mms", "espeak"},
    "as_IN": {"ai4bharat", "mms", "espeak"},
    "or_IN": {"ai4bharat", "mms", "espeak"},
    "pa_IN": {"mms", "espeak"},
    "ur_PK": {"mms", "espeak"},
    "sa_IN": {"mms", "espeak"},
}
```

---

## 6. Transliteration Layer (Romanized Input)

### Problem
Users in India commonly type in Roman script:
- "namaste kaise ho" instead of "नमस्ते कैसे हो"
- "kem cho tamne gamyu" instead of "કેમ છો તમને ગમ્યું"
- "namaskar kasa aahe" instead of "नमस्कार कसा आहे"

Our TTS models expect **native script input**. We need a transliteration layer.

### Solution: Aksharamukha + AI4Bharat IndicXlit

**Two approaches, used together:**

#### Approach 1: Rule-based — Aksharamukha (lightweight, no ML)
- Pure Python library for script-to-script conversion
- Supports all Indian scripts
- `pip install aksharamukha`
- Fast: <1ms per sentence
- Perfect for known transliteration schemes (ITRANS, ISO-15919, Harvard-Kyoto)
- Limitation: Struggles with ambiguous Romanized text

#### Approach 2: ML-based — AI4Bharat IndicXlit (higher accuracy for informal Romanized input)
- Seq2seq neural model trained on real user transliterations
- Handles informal romanization well: "kya haal hai" → "क्या हाल है"
- Supports 21 Indian languages
- `pip install ai4bharat-transliteration`
- Speed: ~10ms per word
- Can be exported to ONNX for faster inference

### Script Detection Algorithm

```python
def detect_script(text):
    """Detect which script the text is written in."""
    SCRIPT_RANGES = {
        'Devanagari': (0x0900, 0x097F),   # Hindi, Marathi, Sanskrit, Nepali
        'Bengali':    (0x0980, 0x09FF),   # Bengali, Assamese
        'Gurmukhi':   (0x0A00, 0x0A7F),   # Punjabi
        'Gujarati':   (0x0A80, 0x0AFF),   # Gujarati
        'Odia':       (0x0B00, 0x0B7F),   # Odia
        'Tamil':      (0x0B80, 0x0BFF),   # Tamil
        'Telugu':     (0x0C00, 0x0C7F),   # Telugu
        'Kannada':    (0x0C80, 0x0CFF),   # Kannada
        'Malayalam':  (0x0D00, 0x0D7F),   # Malayalam
        'Arabic':     (0x0600, 0x06FF),   # Urdu
        'Latin':      (0x0041, 0x007A),   # English / Romanized
    }
    
    script_counts = {}
    for char in text:
        cp = ord(char)
        for script, (start, end) in SCRIPT_RANGES.items():
            if start <= cp <= end:
                script_counts[script] = script_counts.get(script, 0) + 1
    
    if not script_counts:
        return 'Latin'  # Default
    
    return max(script_counts, key=script_counts.get)
```

### Transliteration Pipeline

```
User input: "namaste kaise ho" + language: "hi"
  │
  ├─ Step 1: detect_script("namaste kaise ho") → "Latin"
  │
  ├─ Step 2: Target language is "hi" (Devanagari), input is Latin
  │          → Transliteration needed!
  │
  ├─ Step 3: transliterate("namaste kaise ho", src="Latin", tgt="hi")
  │          → "नमस्ते कैसे हो"
  │
  └─ Step 4: Send "नमस्ते कैसे हो" to Hindi TTS backend
```

**Integration with Go:**

```go
// In text_preprocessor.go
func (p *TextPreprocessor) Preprocess(text, language string) (string, error) {
    // Step 1: Detect script
    script := detectScript(text)
    
    // Step 2: Get target script for language
    targetScript := languageToScript[language] // "hi" → "Devanagari"
    
    // Step 3: If input is Latin but target is not, transliterate
    if script == "Latin" && targetScript != "Latin" {
        transliterated, err := p.transliterate(text, language)
        if err != nil {
            return text, err // Fall through with original text
        }
        return transliterated, nil
    }
    
    return text, nil
}
```

**Python transliteration service (`scripts/transliterate.py`):**
```python
#!/usr/bin/env python3
"""Transliterate Romanized text to native Indian scripts.

Usage:
    echo "namaste kaise ho" | python transliterate.py --language hi
    # Output: नमस्ते कैसे हो
"""
import sys, argparse

def transliterate(text, language):
    """Try IndicXlit first (ML-based, handles informal roman), fall back to Aksharamukha."""
    try:
        from ai4bharat.transliteration import XlitEngine
        engine = XlitEngine(language, beam_width=5)
        words = text.split()
        result = []
        for word in words:
            transliterations = engine.translit_word(word, topk=1)
            result.append(transliterations[language][0] if transliterations.get(language) else word)
        return ' '.join(result)
    except ImportError:
        # Fallback: Aksharamukha
        from aksharamukha import transliterate as aksh
        LANG_TO_SCRIPT = {
            'hi': 'Devanagari', 'mr': 'Devanagari', 'sa': 'Devanagari', 'ne': 'Devanagari',
            'bn': 'Bengali', 'as': 'Bengali',
            'gu': 'Gujarati', 'pa': 'Gurmukhi',
            'ta': 'Tamil', 'te': 'Telugu', 'kn': 'Kannada', 'ml': 'Malayalam',
            'or': 'Oriya', 'ur': 'Urdu',
        }
        target_script = LANG_TO_SCRIPT.get(language, 'Devanagari')
        return aksh.process('IAST', target_script, text)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--language', required=True)
    args = parser.parse_args()
    text = sys.stdin.read().strip()
    print(transliterate(text, args.language))
```

---

## 7. Pace/Speed Control System

### Current State
- `EmotionParams.Speed` exists but:
  - No UI control
  - Only applied as part of emotion system
  - Not documented in API

### New Design

**Unified speed parameter:**
- Range: **0.25x to 4.0x** (1.0 = normal)
- Applied at the **backend level** (not post-processing), preserving audio quality
- Each backend converts to its native speed parameter

**Backend-specific mapping:**
```
Backend     | Native Param        | Conversion
------------|--------------------|-----------------------
Piper       | --length_scale     | length_scale = 1.0 / speed
AI4Bharat   | speed kwarg        | speed = user_speed (direct)
MMS-TTS     | speaking_rate      | speaking_rate = user_speed (direct)
eSpeak-ng   | -s (words/min)     | wpm = 175 * speed
```

**API addition:**
```json
POST /v1/synthesize
{
    "text": "Hello world",
    "language": "en_GB",
    "voice_id": "en_GB-alba-medium",
    "speed": 1.2,          // ◄─── NEW: 0.25 to 4.0, default 1.0
    "emotion": {
        "label": "neutral"
    }
}
```

**UI addition:**
- Horizontal slider labeled "Pace" with markers: 0.25x | 0.5x | 0.75x | 1.0x | 1.5x | 2.0x | 3.0x | 4.0x
- Default position: 1.0x
- Live preview: changes apply to next synthesis

---

## 8. Training Pipeline Redesign

### Current State: Spectral Parameter Matching (NOT real training)
- `train_vits.py` learns 170 spectral parameters (mel gains, F0 shift, etc.)
- Does NOT modify any neural network
- Does NOT produce a new ONNX model
- Achievable voice similarity: ~40-60% at best (cosmetic post-processing)
- **This is fundamentally broken** — it cannot produce a voice that sounds like the reference

### New Design: Real VITS Fine-Tuning

**Core principle: Training MUST produce a real neural model, not parameter tweaks.**

The training system is rebuilt from scratch with:
1. **Real neural network fine-tuning** — modifies model weights, not just post-processing
2. **Quality validation gate** — training only completes if quality threshold met
3. **Comprehensive progress reporting** — WebSocket events at every stage
4. **Checkpoint-based resumption** — training can be paused and resumed
5. **Per-language training paths** — each backend has its own training approach
6. **Automated data quality checks** — rejects poor audio before training begins

**Two training paths, depending on target language's backend:**

### Path A: Piper-based Training (for en_US, en_GB, en_IN, hi, te, ml, ne)

Piper has a well-documented training pipeline:

```
Reference Audio (30s-30min) 
    │
    ├─ Step 1: Audio Quality Gate
    │   - Check sample rate ≥ 16kHz (reject lower)
    │   - Check SNR ≥ 20dB (reject noisy audio)
    │   - Check total duration ≥ 30s (warn if <2min)
    │   - Check for clipping (reject >1% clipped samples)
    │   - Estimate speaker gender (for voice matching)
    │   → Progress: 5%
    │
    ├─ Step 2: Preprocess
    │   - Segment into 2-10s utterances
    │   - Normalize audio levels (-23 LUFS target)
    │   - Remove silence (>500ms) from edges
    │   - Apply denoising if SNR < 30dB
    │   - Generate transcriptions (Whisper or manual)
    │   → Progress: 15%
    │
    ├─ Step 3: Phonemize
    │   - text → phonemes via espeak-ng
    │   - Generate phoneme alignments
    │   - Validate phoneme coverage
    │   → Progress: 20%
    │
    ├─ Step 4: Prepare Dataset
    │   - Format as LJSpeech structure
    │   - Generate metadata.csv
    │   - Split train/val (90/10)
    │   - Compute mel spectrograms
    │   → Progress: 25%
    │
    ├─ Step 5: Fine-tune VITS2
    │   - Start from pre-trained model (e.g., hi_IN-pratham-medium)
    │   - Train on reference audio (500-2000 epochs)
    │   - CPU: 24-72 hours for basic fine-tuning
    │   - Produces PyTorch checkpoint
    │   - Checkpoint saved every 100 epochs (resumable)
    │   - Training loss logged per epoch → WebSocket events
    │   → Progress: 25% → 85% (incremental per epoch)
    │
    ├─ Step 6: Export to ONNX
    │   - checkpoint → .onnx model
    │   - Quantize to INT8 for CPU inference
    │   - Validate ONNX output matches PyTorch output
    │   → Progress: 90%
    │
    ├─ Step 7: Quality Validation
    │   - Synthesize 5 test sentences
    │   - Compute MCD (Mel Cepstral Distortion) vs reference
    │   - Compute PESQ if available
    │   - MUST meet quality_target threshold (default: 80%)
    │   - If below threshold: auto-retry with more epochs or reject
    │   → Progress: 95%
    │
    └─ Step 8: Register
        - Copy .onnx + .json to models/custom/{voice_id}/
        - Update model registry
        - Notify via WebSocket: training complete
        → Progress: 100%
```

**Key dependency:** `piper-phonemize` + `piper-train` (Python packages from Piper project)

### Path B: Coqui TTS Training (for mr, bn, gu, ta, kn, as, or)

For languages using AI4Bharat models:

```
Reference Audio (30s-30min)
    │
    ├─ Step 1: Audio Quality Gate (same as Path A)
    │   → Progress: 5%
    │
    ├─ Step 2: Preprocess (same as Path A)
    │   → Progress: 15%
    │
    ├─ Step 3: Phonemize via espeak-ng
    │   → Progress: 20%
    │
    ├─ Step 4: Prepare Dataset (Coqui TTS format)
    │   → Progress: 25%
    │
    ├─ Step 5: Fine-tune FastPitch
    │   - Start from AI4Bharat base model
    │   - Train on reference audio
    │   - CPU: 12-48 hours
    │   - Produces PyTorch checkpoint
    │   - Checkpoint saved every 50 epochs
    │   → Progress: 25% → 80%
    │
    ├─ Step 6: Fine-tune HiFi-GAN Vocoder (optional)
    │   - Only if base vocoder quality insufficient
    │   - CPU: 4-12 hours additional
    │   → Progress: 80% → 85%
    │
    ├─ Step 7: Export to ONNX
    │   - FastPitch + HiFi-GAN → .onnx
    │   - INT8 quantization
    │   → Progress: 90%
    │
    ├─ Step 8: Quality Validation (same as Path A)
    │   → Progress: 95%
    │
    └─ Step 9: Register
        → Progress: 100%
```

### Training Job Management

```go
// TrainingJob represents a running or completed training job
type TrainingJob struct {
    ID              string            `json:"id"`
    VoiceID         string            `json:"voice_id"`
    Language        string            `json:"language"`
    Status          TrainingStatus    `json:"status"`
    Progress        float64           `json:"progress"`        // 0.0 - 100.0
    CurrentPhase    string            `json:"current_phase"`   // "preprocessing", "training", "exporting"
    CurrentEpoch    int               `json:"current_epoch"`
    TotalEpochs     int               `json:"total_epochs"`
    TrainingLoss    float64           `json:"training_loss"`
    ValidationLoss  float64           `json:"validation_loss"`
    QualityScore    float64           `json:"quality_score"`   // MCD/PESQ score
    StartedAt       time.Time         `json:"started_at"`
    EstimatedETA    time.Duration     `json:"estimated_eta"`
    CheckpointPath  string            `json:"checkpoint_path"`
    Resumable       bool              `json:"resumable"`
    Errors          []string          `json:"errors"`
    Warnings        []string          `json:"warnings"`
    AudioStats      AudioAnalysis     `json:"audio_stats"`     // Input audio quality metrics
}

type AudioAnalysis struct {
    TotalDuration   float64 `json:"total_duration_sec"`
    SampleRate      int     `json:"sample_rate"`
    SNR             float64 `json:"snr_db"`
    ClippingPercent float64 `json:"clipping_percent"`
    UtteranceCount  int     `json:"utterance_count"`
    EstGender       string  `json:"estimated_gender"` // "male", "female", "unknown"
}
```

### Training API Events (WebSocket)

```json
// Sent every epoch during training
{
    "type": "training_progress",
    "job_id": "train_abc123",
    "progress": 45.2,
    "phase": "fine_tuning",
    "epoch": 450,
    "total_epochs": 1000,
    "training_loss": 0.0234,
    "validation_loss": 0.0312,
    "eta_seconds": 14400,
    "message": "Epoch 450/1000 - Loss: 0.0234"
}

// Sent when phase changes
{
    "type": "training_phase_change",
    "job_id": "train_abc123",
    "from_phase": "preprocessing",
    "to_phase": "fine_tuning",
    "message": "Preprocessing complete. Starting neural network fine-tuning..."
}

// Sent on completion
{
    "type": "training_complete",
    "job_id": "train_abc123",
    "quality_score": 85.2,
    "model_path": "models/custom/my-voice.onnx",
    "model_size_mb": 63,
    "training_duration_hours": 36.5,
    "message": "Training complete! Quality score: 85.2/100"
}
```

### Training Configuration (updated defaults)

```yaml
training:
  # Common
  quality_target: 80.0        # MCD-based similarity threshold
  max_training_hours: 72.0    # generous for CPU
  sample_rate: 22050
  use_gpu: false              # explicit: CPU only
  
  # Piper path
  piper_epochs: 1000
  piper_batch_size: 4         # small for CPU memory
  piper_learning_rate: 0.0001
  
  # Coqui path  
  coqui_epochs: 500
  coqui_batch_size: 4
  coqui_learning_rate: 0.001
  
  # Paths
  dataset_dir: "./data/training_datasets"
  checkpoint_dir: "./data/checkpoints"
  custom_model_dir: "./models/custom"
```

### Training Python Scripts (to be created/rewritten)

| Script | Purpose | Status |
|--------|---------|--------|
| `scripts/training/preprocess.py` | Audio preprocessing | **KEEP** (works well) |
| `scripts/training/prepare_dataset.py` | Dataset preparation | **REWRITE** to output proper LJSpeech/Coqui format |
| `scripts/training/train_vits.py` | VITS training | **REWRITE** to use real Piper or Coqui training |
| `scripts/training/train_coqui.py` | NEW: Coqui TTS training | **CREATE** for AI4Bharat language training |
| `scripts/training/export_onnx.py` | ONNX export | **REWRITE** to do actual ONNX export |
| `scripts/training/validate.py` | Quality validation | **CREATE** using PESQ/MCD metrics |

---

## 9. Voice Model Management & Auto-Download

### Problem
Users must manually download voice models. 16+ languages × multiple voices = many models to manage.

### Solution: Model Registry + Auto-Download

**Model registry (`models/registry.json`):**
```json
{
    "version": "2.0",
    "models": {
        "en_GB-alba-medium": {
            "language": "en_GB",
            "backend": "piper",
            "gender": "female",
            "quality": "medium",
            "size_mb": 63,
            "sample_rate": 22050,
            "download_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/alba/medium/en_GB-alba-medium.onnx",
            "config_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/alba/medium/en_GB-alba-medium.onnx.json",
            "checksum_sha256": "..."
        },
        "ml_IN-arjun-medium": {
            "language": "ml_IN",
            "backend": "piper",
            "gender": "male",
            "quality": "medium",
            "size_mb": 63,
            "download_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ml/ml_IN/arjun/medium/ml_IN-arjun-medium.onnx",
            "config_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ml/ml_IN/arjun/medium/ml_IN-arjun-medium.onnx.json"
        }
    }
}
```

**Auto-download on first use:**
```go
func (m *ModelManager) EnsureModel(modelID string) (string, error) {
    // Check if model exists locally
    localPath := filepath.Join(m.modelDir, "voices", modelID + ".onnx")
    if _, err := os.Stat(localPath); err == nil {
        return localPath, nil  // Already downloaded
    }
    
    // Look up in registry
    entry, ok := m.registry[modelID]
    if !ok {
        return "", fmt.Errorf("unknown model: %s", modelID)
    }
    
    // Download model + config
    m.logger.Info("downloading voice model", "model", modelID, "size_mb", entry.SizeMB)
    if err := downloadFile(entry.DownloadURL, localPath); err != nil {
        return "", err
    }
    if entry.ConfigURL != "" {
        downloadFile(entry.ConfigURL, localPath + ".json")
    }
    
    return localPath, nil
}
```

**CLI for model management:**
```bash
# List available models for a language
./bin/voicectl models list --language hi

# Download a specific model
./bin/voicectl models download en_GB-alba-medium

# Download all models for a language
./bin/voicectl models download-all --language mr

# Show installed models
./bin/voicectl models installed
```

---

## 10. API Changes

### Synthesize Endpoint (enhanced)

```
POST /v1/synthesize

Request:
{
    "text": "namaste kaise ho",           // Can be native script OR Romanized
    "language": "hi",                      // Required: language code
    "voice_id": "hi_IN-pratham-medium",    // Optional: specific voice
    "speed": 1.2,                          // NEW: 0.25-4.0, default 1.0
    "transliterate": true,                 // NEW: auto-transliterate if Romanized
    "sample_rate": 22050,
    "output_format": "wav",
    "emotion": {
        "label": "neutral",
        "pitch": 0.0,
        "energy": 0.0
    },
    "custom_voice_id": "",                 // For custom trained voices
}

Response Headers:
    X-Backend: piper                       // NEW: which backend was used
    X-Transliterated: true                 // NEW: whether transliteration was applied
    X-Transliterated-Text: नमस्ते कैसे हो  // NEW: the transliterated text
    X-Speed: 1.2                           // NEW: applied speed
    X-Request-ID: uuid
    X-Latency-Ms: 45

Response Body: audio/wav binary
```

### Voices Endpoint (enhanced)

```
GET /v1/voices?language=hi

Response:
{
    "voices": [
        {
            "id": "hi_IN-pratham-medium",
            "name": "Pratham",
            "language": "hi_IN",
            "gender": "male",
            "backend": "piper",
            "quality": "high",
            "installed": true,
            "size_mb": 63,
            "sample_rate": 22050
        },
        ...
    ],
    "languages": [
        {
            "code": "hi_IN",
            "name": "Hindi",
            "native_name": "हिन्दी",
            "script": "Devanagari",
            "romanized_input": true,
            "backends": ["piper"],
            "voice_count": 3
        },
        ...
    ]
}
```

### New Endpoints

```
POST /v1/transliterate
{
    "text": "namaste kaise ho",
    "language": "hi"
}
→ {"transliterated": "नमस्ते कैसे हो", "script": "Devanagari"}

GET /v1/languages
→ Full list of supported languages with capabilities

POST /v1/models/download
{
    "model_id": "en_GB-alba-medium"
}
→ {"status": "downloading", "progress": 0}

GET /v1/models/status
→ {"models": [...], "downloading": [...]}
```

---

## 11. UI Changes

### Tab 1: Real-time (enhanced)

**New elements:**
1. **Pace slider**: Horizontal slider below text input
   - Range: 0.25x to 4.0x
   - Detents at: 0.5x, 0.75x, 1.0x, 1.25x, 1.5x, 2.0x
   - Default: 1.0x
   - Label: "Speaking Pace: 1.0x (normal)"

2. **Language dropdown (enhanced)**: Shows all 17 languages grouped:
   ```
   ── English ──
   English (US)           🟢 Installed
   English (UK)           🟢 Installed
   English (Indian Accent)🟡 Download (63MB)
   ── Indo-Aryan ──
   Hindi (हिन्दी)           🟢 Installed
   Marathi (मराठी)          🟡 Download (63MB)
   Gujarati (ગુજરાતી)       🟡 Download (63MB)
   Punjabi (ਪੰਜਾਬੀ)         🟡 Download (28MB)
   Bengali (বাংলা)          🟡 Download (63MB)
   Urdu (اُردُو)             🟡 Download (28MB)
   Sanskrit (संस्कृतम्)       🟡 Download (28MB)
   Nepali (नेपाली)          🟢 Installed
   Odia (ଓଡ଼ିଆ)             🟡 Download (63MB)
   Assamese (অসমীয়া)       🟡 Download (63MB)
   ── Dravidian ──
   Telugu (తెలుగు)           🟢 Installed
   Tamil (தமிழ்)            🟡 Download (63MB)
   Kannada (ಕನ್ನಡ)          🟡 Download (63MB)
   Malayalam (മലയാളം)       🟢 Installed
   ```

   **Each language entry shows:** M/F voice indicator, backend badge, install status

3. **Transliteration toggle**: Checkbox "Auto-transliterate Romanized input"
   - When on: "namaste" typed in Latin with Hindi selected → auto-converts to "नमस्ते"
   - Shows live preview of transliterated text below input

4. **Backend indicator**: Small badge showing "Piper" or "AI4Bharat" or "MMS" next to voice selector

### Tab: Model Manager (new tab)

**New tab for downloading and managing voice models:**
- Grid view of all available models grouped by language
- Download button per model
- Progress bar during download
- Storage usage indicator
- Auto-download prompt when selecting an uninstalled language

---

## 12. File Structure & Module Layout

### New/Modified Files

```
TTS-Engine/
├── internal/
│   ├── tts/
│   │   ├── engine.go              # MODIFIED: Add multi-backend routing
│   │   ├── backend.go             # NEW: TTSBackend interface
│   │   ├── backend_piper.go       # NEW: Piper backend implementation
│   │   ├── backend_indic.go       # NEW: AI4Bharat backend (calls Python)
│   │   ├── backend_mms.go         # NEW: MMS-TTS backend (calls Python)
│   │   ├── backend_espeak.go      # NEW: eSpeak-ng backend
│   │   ├── language_router.go     # NEW: Language → backend routing
│   │   ├── transliterator.go      # NEW: Go wrapper for transliteration
│   │   ├── pace_controller.go     # NEW: Speed/pace normalization
│   │   ├── model_manager.go       # NEW: Download + manage voice models
│   │   ├── text_preprocessor.go   # NEW: Script detection + normalization
│   │   ├── voice_profile.go       # KEEP (minor updates)
│   │   ├── voice_transform.go     # KEEP (used for custom voices)
│   │   └── engine_test.go         # UPDATE tests
│   ├── training/
│   │   ├── pipeline.go            # MODIFIED: Add Piper + Coqui paths
│   │   └── trainer.go             # MODIFIED: Real training orchestration
│   └── server/
│       ├── handlers_tts.go        # MODIFIED: Add speed, transliteration
│       ├── handlers_voice.go      # MODIFIED: Enhanced voice listing
│       ├── handlers_models.go     # NEW: Model download/management API
│       └── routes.go              # MODIFIED: New routes
├── scripts/
│   ├── indic_tts.py               # NEW: AI4Bharat inference
│   ├── mms_tts.py                 # NEW: MMS-TTS inference
│   ├── transliterate.py           # NEW: Transliteration service
│   ├── export_indic_onnx.py       # NEW: Export AI4Bharat to ONNX
│   ├── setup_environment.py       # NEW: Auto-setup Python deps
│   ├── training/
│   │   ├── preprocess.py          # KEEP
│   │   ├── prepare_dataset.py     # REWRITE: Proper LJSpeech format
│   │   ├── train_piper.py         # NEW: Real Piper VITS training
│   │   ├── train_coqui.py         # NEW: Real Coqui TTS training
│   │   ├── export_onnx.py         # REWRITE: Actual ONNX export
│   │   └── validate.py            # NEW: Quality validation
│   └── requirements.txt           # UPDATED: All dependencies
├── models/
│   ├── registry.json              # NEW: Model registry
│   ├── voices/                    # Piper ONNX models
│   │   ├── en_US-lessac-medium.onnx      # EXISTING
│   │   ├── en_US-ryan-medium.onnx        # EXISTING
│   │   ├── en_GB-alba-medium.onnx        # NEW: download
│   │   ├── en_GB-cori-medium.onnx        # NEW: download
│   │   ├── en_GB-jenny_dioco-medium.onnx # NEW: download
│   │   ├── ml_IN-arjun-medium.onnx       # NEW: download
│   │   ├── ml_IN-meera-medium.onnx       # NEW: download
│   │   └── ... (existing hi_IN, te_IN, ne_NP)
│   ├── indic/                     # AI4Bharat ONNX models (new)
│   │   ├── mr_IN/
│   │   │   ├── fastpitch.onnx
│   │   │   ├── hifigan.onnx
│   │   │   └── config.json
│   │   ├── bn_IN/
│   │   ├── gu_IN/
│   │   ├── ta_IN/
│   │   ├── kn_IN/
│   │   ├── as_IN/
│   │   └── or_IN/
│   ├── mms/                       # MMS-TTS ONNX models (new)
│   │   ├── pa_IN/
│   │   │   ├── mms_tts.onnx
│   │   │   ├── tokenizer.json
│   │   │   └── config.json
│   │   ├── ur_PK/
│   │   └── sa_IN/
│   └── custom/                    # Custom trained models (existing)
├── web/
│   └── index.html                 # MODIFIED: pace slider, language enhancements
└── config.yaml                    # MODIFIED: new backend config sections
```

---

## 13. Comprehensive Logging & Observability

### Design Principle
**Every API call, every subprocess invocation, every model load, and every error MUST be logged** with structured JSON format. Logs serve three purposes: debugging, performance monitoring, and audit trailing.

### Structured Log Format

Every log entry follows this JSON schema:

```json
{
    "timestamp": "2026-02-17T10:30:45.123Z",
    "level": "info",
    "component": "tts.synthesize",
    "request_id": "req_abc123",
    "caller_ip": "192.168.1.10",
    "message": "Synthesis completed",
    "payload": {
        "text_length": 45,
        "language": "hi_IN",
        "voice_id": "hi_IN-pratham-medium",
        "backend": "piper",
        "speed": 1.2,
        "transliterated": true,
        "sample_rate": 22050,
        "output_format": "wav"
    },
    "response": {
        "audio_duration_ms": 2340,
        "audio_size_bytes": 103248,
        "status_code": 200
    },
    "timing": {
        "total_ms": 156,
        "preprocessing_ms": 12,
        "transliteration_ms": 23,
        "synthesis_ms": 108,
        "postprocessing_ms": 13,
        "queue_wait_ms": 0
    },
    "resources": {
        "memory_used_mb": 245,
        "goroutines": 12,
        "active_workers": 3
    }
}
```

### What Gets Logged

| Category | Events | Level | Details |
|----------|--------|-------|---------|
| **API Calls** | Every REST/gRPC/WS request | INFO | Full request payload (text truncated to 200 chars for privacy), response code, timing |
| **Synthesis** | Each synthesis invocation | INFO | Language, voice, backend, speed, audio duration, latency breakdown |
| **Transliteration** | Each transliteration call | DEBUG | Input script, output script, IndicXlit vs Aksharamukha fallback |
| **Model Loads** | Model loading/unloading | INFO | Model ID, load time, memory usage |
| **Model Downloads** | Download start/progress/complete | INFO | Model ID, size, download speed, checksum validation |
| **Backend Calls** | Each subprocess invocation | DEBUG | Command, args, stdout/stderr, exit code, duration |
| **Training** | Job start/progress/complete/fail | INFO | Job ID, phase, epoch, loss, quality score |
| **Errors** | All errors | ERROR | Full error chain, stack trace, recovery action taken |
| **WebSocket** | Connection open/close/message | DEBUG | Client ID, message type, payload size |
| **Health Checks** | Periodic health probes | DEBUG | Backend status, model availability, memory/CPU usage |
| **Startup/Shutdown** | Server lifecycle | INFO | Config loaded, backends initialized, graceful shutdown progress |

### Go Logging Implementation

```go
// internal/logging/request_logger.go

type RequestLogger struct {
    logger *zap.Logger
}

// LogSynthesis logs a complete synthesis request lifecycle
func (l *RequestLogger) LogSynthesis(ctx context.Context, req *SynthesisRequest, resp *SynthesisResponse, timing *RequestTiming, err error) {
    fields := []zap.Field{
        zap.String("request_id", RequestIDFromContext(ctx)),
        zap.String("caller_ip", CallerIPFromContext(ctx)),
        zap.String("language", req.Language),
        zap.String("voice_id", req.VoiceID),
        zap.String("backend", resp.Backend),
        zap.Float64("speed", req.Speed),
        zap.Int("text_length", len(req.Text)),
        zap.Bool("transliterated", resp.Transliterated),
        zap.Duration("total_latency", timing.Total),
        zap.Duration("preprocessing", timing.Preprocessing),
        zap.Duration("transliteration", timing.Transliteration),
        zap.Duration("synthesis", timing.Synthesis),
        zap.Duration("postprocessing", timing.Postprocessing),
        zap.Duration("queue_wait", timing.QueueWait),
        zap.Float64("audio_duration_sec", resp.AudioDurationSec),
        zap.Int("audio_size_bytes", resp.AudioSizeBytes),
        zap.Int("status_code", resp.StatusCode),
    }

    if err != nil {
        l.logger.Error("synthesis failed", append(fields, zap.Error(err))...)
    } else {
        l.logger.Info("synthesis completed", fields...)
    }
}
```

### Request Timing Breakdown

Every request records a multi-stage timing breakdown:

```go
type RequestTiming struct {
    Total           time.Duration // Wall-clock total
    QueueWait       time.Duration // Time waiting for worker
    Preprocessing   time.Duration // Script detection + normalization
    Transliteration time.Duration // Romanized → native script
    ModelLoad       time.Duration // Model loading (if cold start)
    Synthesis       time.Duration // Actual TTS inference
    Postprocessing  time.Duration // Resampling, encoding, voice transform
}
```

### Log Configuration

```yaml
logging:
  level: "info"                  # "debug", "info", "warn", "error"
  format: "json"                 # "json" or "console" (pretty-printed for dev)
  output: "stdout"               # "stdout", "stderr", "file"
  file_path: "./logs/tts-engine.log"
  max_size_mb: 100               # Max size before rotation
  max_backups: 10                # Number of rotated files to keep
  max_age_days: 30               # Days to retain old log files
  compress: true                 # Compress rotated files
  log_request_payloads: true     # Log request text (truncated)
  log_response_headers: true     # Log X-Backend, X-Latency headers
  slow_request_threshold_ms: 500 # Log WARN for requests exceeding this
  metrics_interval_sec: 60       # Periodic resource usage logging
```

### Metrics Integration

All key metrics exposed as Prometheus counters/histograms:

```go
var (
    synthesisTotal = prometheus.NewCounterVec(
        prometheus.CounterOpts{Name: "tts_synthesis_total", Help: "Total synthesis requests"},
        []string{"language", "backend", "status"},
    )
    synthesisLatency = prometheus.NewHistogramVec(
        prometheus.HistogramOpts{Name: "tts_synthesis_latency_seconds", Help: "Synthesis latency"},
        []string{"language", "backend"},
    )
    synthesisAudioDuration = prometheus.NewHistogramVec(
        prometheus.HistogramOpts{Name: "tts_synthesis_audio_duration_seconds", Help: "Generated audio duration"},
        []string{"language"},
    )
    activeWorkers = prometheus.NewGauge(
        prometheus.GaugeOpts{Name: "tts_active_workers", Help: "Currently active synthesis workers"},
    )
    modelMemoryUsage = prometheus.NewGaugeVec(
        prometheus.GaugeOpts{Name: "tts_model_memory_bytes", Help: "Memory used by loaded models"},
        []string{"model_id", "backend"},
    )
    transliterationTotal = prometheus.NewCounterVec(
        prometheus.CounterOpts{Name: "tts_transliteration_total", Help: "Transliteration requests"},
        []string{"language", "engine"}, // engine = "indicxlit" or "aksharamukha"
    )
)
```

---

## 14. Production Readiness

### Error Handling Strategy

**Every failure path MUST be handled gracefully.** No panics, no silent failures, no hung goroutines.

#### Error Classification

| Error Type | Action | User Response | Log Level |
|------------|--------|---------------|-----------|
| **Backend unavailable** | Try next backend in priority chain | Synthesize with fallback, include `X-Fallback: true` header | WARN |
| **Model not downloaded** | Auto-download if network available, else fallback | Return error with download instruction, or auto-download | WARN |
| **Transliteration failed** | Pass original text to TTS | Synthesize with original text, include `X-Transliteration-Failed: true` | WARN |
| **Python subprocess crash** | Retry once, then fallback to eSpeak | Return degraded audio with warning | ERROR |
| **Out of memory** | Release LRU model cache, retry | Return error if still OOM | ERROR |
| **Invalid input** | Validate before processing | Return 400 with detailed error | INFO |
| **Synthesis timeout** | Kill subprocess, return partial or error | Return 408 with timeout details | ERROR |
| **Training job failure** | Save checkpoint, mark as failed-resumable | WebSocket notification with error details | ERROR |

#### Graceful Degradation Chain

```
Primary Backend (Piper/AI4Bharat/MMS)
    │ fails
    ▼
Secondary Backend (next in priority)
    │ fails
    ▼
eSpeak-ng (always available, robotic quality)
    │ fails
    ▼
Return error with actionable message
```

### Memory Management

```go
// ModelCache with LRU eviction and memory budgets
type ModelCache struct {
    mu          sync.RWMutex
    models      map[string]*LoadedModel
    lruOrder    *list.List
    maxMemoryMB int64          // e.g., 2048 (2GB)
    currentMB   int64
    logger      *zap.Logger
}

type LoadedModel struct {
    ID          string
    Backend     string
    MemoryMB    int64
    LastUsed    time.Time
    UseCount    int64
    lruElement  *list.Element
}

func (c *ModelCache) EnsureLoaded(modelID string) (*LoadedModel, error) {
    c.mu.Lock()
    defer c.mu.Unlock()
    
    // Check if already loaded
    if m, ok := c.models[modelID]; ok {
        m.LastUsed = time.Now()
        m.UseCount++
        c.lruOrder.MoveToFront(m.lruElement)
        return m, nil
    }
    
    // Evict LRU models until we have space
    estimatedMB := estimateModelMemory(modelID)
    for c.currentMB + estimatedMB > c.maxMemoryMB && c.lruOrder.Len() > 0 {
        c.evictLRU()
    }
    
    // Load model
    return c.loadModel(modelID)
}
```

### Connection & Resource Pooling

```go
type ResourceConfig struct {
    // Worker pool
    MaxWorkers        int           `yaml:"max_workers"`        // Default: NumCPU
    WorkerQueueSize   int           `yaml:"worker_queue_size"`  // Default: 100
    WorkerTimeout     time.Duration `yaml:"worker_timeout"`     // Default: 60s
    
    // Python subprocess pool
    PythonPoolSize    int           `yaml:"python_pool_size"`   // Default: 2
    PythonIdleTimeout time.Duration `yaml:"python_idle_timeout"` // Default: 5min
    
    // Memory
    MaxModelMemoryMB  int64         `yaml:"max_model_memory_mb"` // Default: 2048
    MaxAudioBufferMB  int           `yaml:"max_audio_buffer_mb"` // Default: 256
    
    // Timeouts
    SynthesisTimeout  time.Duration `yaml:"synthesis_timeout"`   // Default: 30s
    DownloadTimeout   time.Duration `yaml:"download_timeout"`    // Default: 10min
    TrainingCheckInterval time.Duration `yaml:"training_check_interval"` // Default: 5s
}
```

### Health Check System

```go
// HealthCheck runs comprehensive system health validation
type HealthCheck struct {
    Backends    map[string]BackendHealth  `json:"backends"`
    Models      ModelHealth               `json:"models"`
    System      SystemHealth              `json:"system"`
    Overall     string                    `json:"overall"` // "healthy", "degraded", "unhealthy"
}

type BackendHealth struct {
    Available   bool          `json:"available"`
    Latency     time.Duration `json:"latency"`       // Test synthesis latency
    LastError   string        `json:"last_error"`
    ModelCount  int           `json:"model_count"`
}

type SystemHealth struct {
    MemoryUsedMB    int64     `json:"memory_used_mb"`
    MemoryTotalMB   int64     `json:"memory_total_mb"`
    CPUPercent      float64   `json:"cpu_percent"`
    GoroutineCount  int       `json:"goroutine_count"`
    ActiveWorkers   int       `json:"active_workers"`
    QueuedRequests  int       `json:"queued_requests"`
    Uptime          string    `json:"uptime"`
}
```

### Input Validation

```go
func validateSynthesisRequest(req *SynthesisRequest) error {
    if req.Text == "" {
        return &ValidationError{Field: "text", Message: "text is required"}
    }
    if len(req.Text) > 10000 {
        return &ValidationError{Field: "text", Message: "text exceeds 10,000 character limit"}
    }
    if req.Speed < 0.25 || req.Speed > 4.0 {
        return &ValidationError{Field: "speed", Message: "speed must be between 0.25 and 4.0"}
    }
    if !isValidLanguage(req.Language) {
        return &ValidationError{
            Field:   "language",
            Message: fmt.Sprintf("unsupported language: %s. Supported: %v", req.Language, supportedLanguages()),
        }
    }
    if req.VoiceID != "" && !isValidVoice(req.VoiceID, req.Language) {
        return &ValidationError{
            Field:   "voice_id",
            Message: fmt.Sprintf("voice %s not available for language %s", req.VoiceID, req.Language),
        }
    }
    return nil
}
```

### Graceful Shutdown

```go
func (s *Server) Shutdown(ctx context.Context) error {
    s.logger.Info("initiating graceful shutdown")
    
    // 1. Stop accepting new requests
    s.listener.Close()
    
    // 2. Wait for in-flight requests (with timeout)
    s.logger.Info("waiting for in-flight requests", zap.Int("count", s.activeRequests.Load()))
    select {
    case <-s.allRequestsDone:
        s.logger.Info("all requests completed")
    case <-ctx.Done():
        s.logger.Warn("shutdown timeout, forcefully closing", zap.Int("remaining", s.activeRequests.Load()))
    }
    
    // 3. Save training checkpoints
    if s.trainer.HasActiveJobs() {
        s.logger.Info("saving training checkpoints")
        s.trainer.SaveAllCheckpoints()
    }
    
    // 4. Release models and close backends
    for name, backend := range s.backends {
        s.logger.Info("closing backend", zap.String("backend", name))
        backend.Close()
    }
    
    // 5. Flush logs
    s.logger.Sync()
    return nil
}
```

---

## 15. Scalability & Future-Readiness

### GPU-Aware Architecture

The system is designed CPU-first but is **GPU-ready** without architectural changes:

```go
// DeviceManager detects and manages compute devices
type DeviceManager struct {
    HasCUDA     bool
    HasROCm     bool
    GPUMemoryMB int64
    CPUCores    int
    CPUThreads  int
}

func NewDeviceManager() *DeviceManager {
    dm := &DeviceManager{
        CPUCores:   runtime.NumCPU(),
        CPUThreads: runtime.GOMAXPROCS(0),
    }
    
    // Probe for GPU availability
    dm.HasCUDA = probeNvidiaSMI()    // nvidia-smi check
    dm.HasROCm = probeROCmSMI()     // rocm-smi check
    
    if dm.HasCUDA {
        dm.GPUMemoryMB = getGPUMemory()
    }
    
    return dm
}

// SelectONNXProvider returns the best ONNX Runtime execution provider
func (dm *DeviceManager) SelectONNXProvider() string {
    if dm.HasCUDA {
        return "CUDAExecutionProvider"   // GPU inference: 5-10x faster
    }
    if dm.HasROCm {
        return "ROCMExecutionProvider"
    }
    return "CPUExecutionProvider"         // Always available
}
```

### Worker Pool Auto-Scaling

```go
// WorkerPool auto-scales based on hardware and load
type WorkerPool struct {
    minWorkers   int
    maxWorkers   int
    currentWorkers int
    queue        chan *SynthesisTask
    device       *DeviceManager
}

func NewWorkerPool(device *DeviceManager) *WorkerPool {
    pool := &WorkerPool{
        device: device,
    }
    
    if device.HasCUDA {
        // GPU: fewer workers needed (GPU handles parallelism)
        pool.minWorkers = 1
        pool.maxWorkers = 4
    } else {
        // CPU: scale with cores (leave 1 core for server)
        pool.minWorkers = 1
        pool.maxWorkers = max(1, device.CPUCores - 1)
    }
    
    pool.queue = make(chan *SynthesisTask, pool.maxWorkers * 10)
    return pool
}
```

### Quality-First Design

**Key principle: "We can trade time but CANNOT trade quality in any case."**

| Scenario | CPU Behavior | GPU Behavior |
|----------|-------------|-------------|
| **Normal synthesis** | Full quality, ~30-200ms | Full quality, ~5-30ms |
| **High load** | Queue requests, maintain quality | Process in parallel, maintain quality |
| **Model loading** | Lazy load, cache aggressively | Preload all models to GPU memory |
| **Training** | 24-72 hours, full quality | 2-8 hours, full quality |
| **Batch synthesis** | Sequential with progress reporting | Parallel batched inference |

**What we NEVER do to save time:**
- ❌ Never reduce model quality/bit depth during inference
- ❌ Never skip transliteration steps
- ❌ Never truncate input text silently
- ❌ Never use a lower-quality backend when the proper one is available
- ❌ Never skip quality validation in training

### Horizontal Scaling Design

```yaml
# For future multi-instance deployment
scaling:
  mode: "single"                 # "single" or "cluster"
  
  # Single-instance optimization
  single:
    worker_count: "auto"         # auto = NumCPU - 1
    model_cache_mb: 2048
    preload_languages: ["en_US", "hi_IN"]  # Preload most-used
    
  # Cluster mode (future)
  cluster:
    discovery: "k8s"             # "k8s", "consul", "static"
    load_balancer: "round-robin" # "round-robin", "least-connections", "language-affinity"
    language_affinity: true      # Route same-language requests to same instance
    shared_model_cache: "/mnt/models"  # Shared NFS/PVC for models
```

### Plugin Architecture (Future)

```go
// BackendPlugin allows registering new TTS backends without code changes
type BackendPlugin interface {
    TTSBackend
    
    // Metadata for plugin management
    Version() string
    Author() string
    Dependencies() []string
    
    // Configuration
    DefaultConfig() map[string]interface{}
    Configure(config map[string]interface{}) error
}

// Plugin registry — new backends can be added as separate Go packages or Python scripts
var pluginRegistry = map[string]func() BackendPlugin{
    "piper":     newPiperBackend,
    "ai4bharat": newAI4BharatBackend,
    "mms":       newMMSBackend,
    "espeak":    newESpeakBackend,
    // Future: "coqui", "tortoise", "bark", "openvoice", etc.
}
```

---

## 16. Chunk-Based Processing & Progress Reporting

### Design Principle
All long-running operations MUST report progress. Users should never see a "loading..." spinner without knowing what's happening and how long it will take.

### Synthesis: Chunk-Based Processing

For long texts, synthesis is split into chunks (sentences) and processed incrementally:

```go
// ChunkedSynthesizer handles long text synthesis with progress
type ChunkedSynthesizer struct {
    backend    TTSBackend
    splitter   SentenceSplitter
    logger     *RequestLogger
}

type SynthesisProgress struct {
    RequestID     string  `json:"request_id"`
    Status        string  `json:"status"`          // "processing", "completed", "error"
    TotalChunks   int     `json:"total_chunks"`
    CompletedChunks int   `json:"completed_chunks"`
    Progress      float64 `json:"progress"`         // 0.0 - 100.0
    CurrentChunk  string  `json:"current_chunk"`    // Text being synthesized (truncated)
    ElapsedMs     int64   `json:"elapsed_ms"`
    EstimatedETA  int64   `json:"estimated_eta_ms"`
    AudioReady    bool    `json:"audio_ready"`      // Partial audio available for streaming
}

func (cs *ChunkedSynthesizer) SynthesizeWithProgress(
    ctx context.Context, 
    text string, 
    language string, 
    voiceID string, 
    speed float64,
    progressChan chan<- SynthesisProgress,
) ([]float32, error) {
    // Split text into sentences (language-aware)
    chunks := cs.splitter.Split(text, language)
    
    var allAudio []float32
    start := time.Now()
    
    for i, chunk := range chunks {
        // Report progress
        progressChan <- SynthesisProgress{
            Status:        "processing",
            TotalChunks:   len(chunks),
            CompletedChunks: i,
            Progress:      float64(i) / float64(len(chunks)) * 100,
            CurrentChunk:  truncate(chunk, 50),
            ElapsedMs:     time.Since(start).Milliseconds(),
            EstimatedETA:  estimateETA(start, i, len(chunks)),
        }
        
        // Synthesize this chunk
        audio, _, err := cs.backend.Synthesize(chunk, language, voiceID, speed)
        if err != nil {
            return nil, fmt.Errorf("chunk %d/%d failed: %w", i+1, len(chunks), err)
        }
        
        allAudio = append(allAudio, audio...)
    }
    
    // Final progress
    progressChan <- SynthesisProgress{
        Status:          "completed",
        TotalChunks:     len(chunks),
        CompletedChunks: len(chunks),
        Progress:        100.0,
        ElapsedMs:       time.Since(start).Milliseconds(),
        AudioReady:      true,
    }
    
    return allAudio, nil
}
```

### Language-Aware Sentence Splitting

```go
// SentenceSplitter splits text into chunks respecting language boundaries
type SentenceSplitter struct{}

func (s *SentenceSplitter) Split(text, language string) []string {
    // Different terminators per script/language
    var terminators []rune
    switch {
    case language == "hi_IN" || language == "mr_IN" || language == "sa_IN" || language == "ne_NP":
        terminators = []rune{'।', '|', '.', '!', '?', '\n'}  // Devanagari purna viram
    case language == "bn_IN" || language == "as_IN":
        terminators = []rune{'।', '.', '!', '?', '\n'}
    case language == "ta_IN":
        terminators = []rune{'.', '!', '?', '।', '\n'}
    case language == "ur_PK":
        terminators = []rune{'۔', '.', '!', '?', '\n'}  // Urdu full stop
    default:
        terminators = []rune{'.', '!', '?', ';', '\n'}
    }
    
    return splitByTerminators(text, terminators, 200) // Max 200 chars per chunk
}
```

### WebSocket Progress Events

```javascript
// Client-side WebSocket handling for progress
ws.onmessage = function(event) {
    const msg = JSON.parse(event.data);
    
    switch(msg.type) {
        case "synthesis_progress":
            updateProgressBar(msg.progress);
            updateStatus(`Processing chunk ${msg.completed_chunks}/${msg.total_chunks}...`);
            updateETA(`ETA: ${formatDuration(msg.estimated_eta_ms)}`);
            break;
            
        case "synthesis_chunk_ready":
            // Stream partial audio as it's ready
            appendAudioChunk(msg.audio_data);
            break;
            
        case "synthesis_complete":
            hideProgressBar();
            playFullAudio();
            break;
            
        case "training_progress":
            updateTrainingProgress(msg.progress);
            updateTrainingLoss(msg.training_loss);
            updateEpochCounter(`${msg.epoch}/${msg.total_epochs}`);
            break;
            
        case "model_download_progress":
            updateDownloadProgress(msg.model_id, msg.progress);
            break;
    }
};
```

### HTTP Streaming (Server-Sent Events)

For REST clients that can't use WebSocket:

```go
// SSE endpoint for synthesis progress
// GET /v1/synthesize/stream?request_id=xxx
func (h *Handler) handleSynthesizeStream(w http.ResponseWriter, r *http.Request) {
    w.Header().Set("Content-Type", "text/event-stream")
    w.Header().Set("Cache-Control", "no-cache")
    w.Header().Set("Connection", "keep-alive")
    
    flusher, _ := w.(http.Flusher)
    
    for progress := range progressChan {
        data, _ := json.Marshal(progress)
        fmt.Fprintf(w, "event: progress\ndata: %s\n\n", data)
        flusher.Flush()
    }
}
```

### Progress for All Long Operations

| Operation | Progress Events | Channel |
|-----------|----------------|---------|
| **Synthesis (long text)** | Per-sentence chunk progress | WebSocket + SSE |
| **Model download** | Bytes downloaded / total | WebSocket + SSE |
| **Training** | Per-epoch loss + phase changes | WebSocket + SSE |
| **ONNX export** | Phase progress (load/export/validate) | WebSocket + SSE |
| **Batch synthesis** | Per-item progress | WebSocket + SSE |
| **Transliteration (batch)** | Per-sentence progress | WebSocket + SSE |

---

## 17. Implementation Phases & Order

### Phase 1: Foundation
**Goal: Multi-backend interface + language routing**

1. Create `backend.go` with `TTSBackend` interface
2. Refactor existing Piper code into `backend_piper.go`
3. Create `language_router.go`
4. Remove all fake cross-language fallback entries from `voiceForLanguage`
5. Create `pace_controller.go` with speed→length_scale conversion
6. Update `engine.go` to use multi-backend routing
7. Update `SynthesisRequest` to add `Speed` field
8. Update `handlers_tts.go` to accept `speed` parameter

### Phase 2: British English + Indian English + New Piper Models
**Goal: en_GB, en_IN, and ml_IN working**

1. Create `model_manager.go` with auto-download
2. Create `models/registry.json` with all Piper model URLs
3. Download en_GB models (alba, cori, jenny_dioco, alan, northern_english_male)
4. Download ml_IN models (arjun, meera)
5. Update voice listing in `handlers_tts.go`
6. Test British English synthesis

### Phase 3: Transliteration Layer
**Goal: Romanized input → native script**

1. Create `scripts/transliterate.py`
2. Install `aksharamukha` and `ai4bharat-transliteration` in Python env
3. Create `transliterator.go` Go wrapper (calls Python subprocess)
4. Create `text_preprocessor.go` with script detection
5. Integrate into synthesis pipeline (before TTS)
6. Add `transliterate` flag to API
7. Update UI with transliteration toggle

### Phase 4: AI4Bharat Backend
**Goal: Marathi, Bengali, Gujarati, Tamil, Kannada working**

1. Create `scripts/indic_tts.py` inference script
2. Download AI4Bharat FastPitch + HiFi-GAN checkpoints
3. Create `scripts/export_indic_onnx.py` for ONNX export
4. Export models to ONNX format
5. Create `backend_indic.go`
6. Test each language with native script input
7. Test each language with Romanized input (via transliteration)

### Phase 5: MMS-TTS Backend
**Goal: Punjabi, Urdu, Sanskrit working with M/F voices**

1. Create `scripts/mms_tts.py` inference script
2. Download MMS-TTS models from HuggingFace
3. Create `backend_mms.go`
4. Test each language

### Phase 6: Training Pipeline Rebuild
**Goal: Real VITS fine-tuning for custom voices**

1. Rewrite `scripts/training/prepare_dataset.py` for proper LJSpeech format
2. Create `scripts/training/train_piper.py` using piper-phonemize + training
3. Create `scripts/training/train_coqui.py` for AI4Bharat languages
4. Rewrite `scripts/training/export_onnx.py` for actual ONNX export
5. Create `scripts/training/validate.py` for quality metrics
6. Update `internal/training/pipeline.go` and `trainer.go`
7. Test training with a short Hindi audio clip

### Phase 7: UI Enhancement
**Goal: User-facing improvements**

1. Add pace slider to web/index.html
2. Enhance language dropdown with grouping, download indicators
3. Add transliteration toggle and preview
4. Add Model Manager tab
5. Update voice cards with backend indicators
6. Test full UI flow

### Phase 8: Logging, Production Readiness & Chunk Processing
**Goal: Production-grade observability and reliability**

1. Implement structured JSON logging (`internal/logging/request_logger.go`)
2. Add request timing breakdown (preprocessing, transliteration, synthesis, postprocessing)
3. Implement `ModelCache` with LRU eviction and memory budgets
4. Add graceful degradation chain for backend failures
5. Implement `ChunkedSynthesizer` for long text processing with progress
6. Add WebSocket progress events for synthesis, training, downloads
7. Add SSE endpoint `/v1/synthesize/stream` for REST progress
8. Implement GPU-aware `DeviceManager` with auto-detection
9. Add auto-scaling `WorkerPool` based on CPU/GPU availability
10. Add comprehensive input validation with descriptive errors
11. Implement graceful shutdown with checkpoint saving
12. Set up Prometheus metrics for all key operations

### Phase 9: Testing & Polish
**Goal: End-to-end quality validation**

1. Test all 16 languages with native script input
2. Test all Indian languages with Romanized input
3. Test pace at 0.5x, 1.0x, 1.5x, 2.0x for each backend
4. Test custom voice training flow
5. Test model auto-download
6. Update ARCHITECTURE.md and README.md
7. Cross-platform test (Windows + Linux)

---

## 18. Detailed Task Breakdown

### Go Code Changes

| # | File | Type | Description |
|---|------|------|-------------|
| 1 | `internal/tts/backend.go` | CREATE | TTSBackend interface, VoiceInfo struct |
| 2 | `internal/tts/backend_piper.go` | CREATE | Extract Piper logic from engine.go |
| 3 | `internal/tts/backend_indic.go` | CREATE | AI4Bharat backend (Python subprocess) |
| 4 | `internal/tts/backend_mms.go` | CREATE | MMS-TTS backend (Python subprocess) |
| 5 | `internal/tts/backend_espeak.go` | CREATE | eSpeak-ng backend |
| 6 | `internal/tts/language_router.go` | CREATE | Language → backend routing |
| 7 | `internal/tts/pace_controller.go` | CREATE | Speed normalization |
| 8 | `internal/tts/text_preprocessor.go` | CREATE | Script detection + transliteration |
| 9 | `internal/tts/transliterator.go` | CREATE | Python subprocess for transliteration |
| 10 | `internal/tts/model_manager.go` | CREATE | Model registry + download + cache |
| 11 | `internal/tts/chunked_synthesizer.go` | CREATE | Chunk-based processing with progress |
| 12 | `internal/tts/engine.go` | MODIFY | Use multi-backend, remove fake fallbacks |
| 13 | `internal/server/handlers_tts.go` | MODIFY | Add speed param, transliteration, progress |
| 14 | `internal/server/handlers_models.go` | CREATE | Model download API |
| 15 | `internal/server/routes.go` | MODIFY | New routes |
| 16 | `internal/server/middleware.go` | MODIFY | Request logging, timing, request ID injection |
| 17 | `internal/config/config.go` | MODIFY | Backend + logging + resource configs |
| 18 | `internal/logging/request_logger.go` | CREATE | Structured request/response logging |
| 19 | `internal/tts/device_manager.go` | CREATE | GPU detection + compute device management |
| 20 | `internal/tts/worker_pool.go` | CREATE | Auto-scaling worker pool |
| 21 | `internal/tts/model_cache.go` | CREATE | LRU model cache with memory budgets |

### Python Scripts

| # | File | Type | Description |
|---|------|------|-------------|
| 22 | `scripts/indic_tts.py` | CREATE | AI4Bharat inference |
| 23 | `scripts/mms_tts.py` | CREATE | MMS-TTS inference |
| 24 | `scripts/transliterate.py` | CREATE | Transliteration service |
| 25 | `scripts/export_indic_onnx.py` | CREATE | ONNX export tool |
| 26 | `scripts/setup_environment.py` | CREATE | Auto-setup Python deps |
| 27 | `scripts/training/train_piper.py` | CREATE | Real Piper training |
| 28 | `scripts/training/train_coqui.py` | CREATE | Real Coqui training |
| 29 | `scripts/training/prepare_dataset.py` | REWRITE | Proper format |
| 30 | `scripts/training/export_onnx.py` | REWRITE | Actual ONNX export |
| 31 | `scripts/training/validate.py` | CREATE | Quality metrics |
| 32 | `scripts/requirements.txt` | UPDATE | All dependencies |

### Config & Data

| # | File | Type | Description |
|---|------|------|-------------|
| 33 | `models/registry.json` | CREATE | Model registry |
| 34 | `config.yaml` | MODIFY | Backend + logging + resource sections |
| 35 | `web/index.html` | MODIFY | UI enhancements (pace, progress, languages) |

---

## 19. Model Download URLs & Sizes

### Piper Models (New Downloads Required)

| Model | Language | Size | Download URL |
|-------|----------|------|-------------|
| en_GB-alba-medium | English GB (F) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/alba/medium/en_GB-alba-medium.onnx` |
| en_GB-cori-medium | English GB (F) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/cori/medium/en_GB-cori-medium.onnx` |
| en_GB-cori-high | English GB (F High) | ~105MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/cori/high/en_GB-cori-high.onnx` |
| en_GB-jenny_dioco-medium | English GB (F) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium.onnx` |
| en_GB-alan-medium | English GB (M) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/alan/medium/en_GB-alan-medium.onnx` |
| en_GB-northern_english_male-medium | English GB (M) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium.onnx` |
| en_GB-semaine-medium | English GB (Expr.) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/semaine/medium/en_GB-semaine-medium.onnx` |
| en_GB-vctk-medium | English GB (Multi) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/vctk/medium/en_GB-vctk-medium.onnx` |
| ml_IN-arjun-medium | Malayalam (M) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ml/ml_IN/arjun/medium/ml_IN-arjun-medium.onnx` |
| ml_IN-meera-medium | Malayalam (F) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ml/ml_IN/meera/medium/ml_IN-meera-medium.onnx` |
| ne_NP-chitwan-medium | Nepali (Alt) | ~63MB | `https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ne/ne_NP/chitwan/medium/ne_NP-chitwan-medium.onnx` |

### AI4Bharat Models (for Marathi, Bengali, Gujarati, Tamil, Kannada, Assamese, Odia)

Source: https://github.com/AI4Bharat/Indic-TTS/releases/tag/v1-checkpoints-release

Each language has FastPitch + HiFi-GAN checkpoints (~200MB per language pair).

### MMS-TTS Models (for Punjabi, Urdu, Sanskrit)

Source: HuggingFace `facebook/mms-tts-*`

| Model | Language | Size |
|-------|----------|------|
| `facebook/mms-tts-pan` | Punjabi | ~140MB |
| `facebook/mms-tts-urd` | Urdu | ~140MB |
| `facebook/mms-tts-san` | Sanskrit | ~140MB |

### Total Storage Estimate

| Category | Count | Size |
|----------|-------|------|
| Existing Piper models | 8 | ~500MB |
| New Piper models (en_GB + ml_IN) | 10 | ~630MB |
| AI4Bharat models (7 languages) | 14 | ~1.4GB |
| MMS models (3 languages) | 3 | ~420MB |
| **Total** | **35** | **~3GB** |

Note: Users only download what they need. Minimum install (English only) remains ~130MB.

---

## 20. Risk Analysis & Mitigations

| Risk | Impact | Likelihood | Mitigation |
|------|--------|-----------|------------|
| AI4Bharat checkpoints → ONNX export fails | High | Medium | Fallback: run PyTorch CPU inference via subprocess. Still works, just slower. |
| MMS-TTS quality insufficient for Punjabi/Urdu | Medium | Medium | eSpeak-ng fallback is always available. Quality is robotic but intelligible. |
| CPU training takes >72 hours | Medium | Low | The `max_training_hours` cap prevents runaway jobs. Smaller datasets train faster. |
| Python dependency conflicts | Medium | Medium | Use isolated venv. `setup_environment.py` handles this. |
| Piper binary not available on macOS ARM | Low | Low | Build from source via Makefile, or use Python-based fallback. |
| Transliteration accuracy for informal input | Medium | Medium | IndicXlit handles common patterns well. Optional: users can type in native script. |
| Large model download sizes (~3GB total) | Low | Low | Lazy download: only download when language first requested. Model registry shows size. |
| IndicXlit model takes long initial load | Low | Medium | Cache loaded model for session lifetime. First request slower, subsequent fast. |

---

## Summary: What This Plan Achieves

### Before (Current State)
- ❌ Only US English works well
- ❌ 7 of 11 languages produce garbage (cross-language fallback)
- ❌ No British English or Indian English accent
- ❌ No Marathi, Gujarati, Punjabi, Urdu, Sanskrit
- ❌ No pace/speed control in UI
- ❌ Romanized input not handled
- ❌ Training produces cosmetic changes, not real voice models
- ❌ Misleading script names (train_vits.py, export_onnx.py)
- ❌ No structured logging or observability
- ❌ No progress reporting for long operations
- ❌ No memory management or graceful degradation
- ❌ Some languages only have single-gender voices

### After (This Plan)
- ✅ **17 languages** with **real, dedicated models** for each
- ✅ **Indian English accent** (en_IN) — natural Indian-accented English voices
- ✅ **British English** (8 en_GB voices)
- ✅ **Male AND female voices** for every single language — guaranteed
- ✅ Marathi, Gujarati, Punjabi, Urdu, Sanskrit, Bengali, Tamil, Kannada, Assamese, Odia
- ✅ Full pace control (0.25x to 4.0x) with per-backend optimization
- ✅ Romanized input → native script (IndicXlit + Aksharamukha)
- ✅ **Real VITS/FastPitch fine-tuning** for custom voice training — actual neural models
- ✅ Auto-download models on first use
- ✅ **Comprehensive structured JSON logging** — every API call, timing, payload, response
- ✅ **Chunk-based processing** with real-time progress via WebSocket/SSE
- ✅ **Production-ready** — LRU model cache, memory budgets, graceful degradation, health checks
- ✅ **GPU-aware architecture** — CPU-first, auto-detects and uses GPU when available
- ✅ **Scalable** — auto-scaling worker pool, plugin architecture for future backends
- ✅ CPU-first: everything works without GPU (we trade time, not quality)
- ✅ Cross-platform: Windows, Linux (Ubuntu/Debian), macOS
- ✅ Offline: no internet needed for inference (only for model download)
- ✅ Quality preserved: Piper ★★★★★, AI4Bharat ★★★★☆, MMS ★★★☆☆

### Key Principle: No Compromises on Quality
- Every language has a **real, purpose-trained model** — no cross-language hacks
- Every language has **both male and female voices** — no gender gaps
- If a model isn't available, we say so honestly rather than producing garbage
- Training produces **real neural voice models**, not cosmetic parameter tweaks
- Speed/pace applied at the **synthesis level** (not post-processing), preserving quality
- **We can trade time but CANNOT trade quality** — CPU takes longer but output is identical to GPU
- All operations report progress — users always know what's happening and when it will finish
