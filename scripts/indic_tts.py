#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI4Bharat Indic-TTS inference script.

Provides high-quality TTS for 7 Indian languages using AI4Bharat's
FastPitch + HiFi-GAN architecture. Supports both PyTorch (via Coqui TTS)
and ONNX Runtime inference paths.

Supported languages: Marathi (mr), Bengali (bn), Gujarati (gu),
Tamil (ta), Kannada (kn), Assamese (as), Odia (or).

Usage:
    echo "नमस्कार" | python indic_tts.py --language mr --output output.wav --speed 1.0
    echo "নমস্কার" | python indic_tts.py --language bn --output output.wav --speed 0.8
    python indic_tts.py --language ta --text "வணக்கம்" --output output.wav
    python indic_tts.py --language mr --text "नमस्कार कसे आहात" --output output.wav --voice male --speed 1.2

Exit codes:
    0 — success
    1 — invalid arguments / missing dependencies
    2 — model not found
    3 — synthesis failed

Output (stdout JSON):
    {"status": "ok", "sample_rate": 22050, "duration_sec": 1.23, "backend": "coqui"|"onnx"}
"""
from __future__ import print_function

import argparse
import json
import os
import struct
import sys
import time
import warnings

# Suppress noisy warnings from ML libraries
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np

# ============================================================================
# Language configuration
# ============================================================================

SUPPORTED_LANGUAGES = {
    "mr": {"name": "Marathi",   "script": "Devanagari", "espeak_voice": "mr"},
    "bn": {"name": "Bengali",   "script": "Bengali",    "espeak_voice": "bn"},
    "gu": {"name": "Gujarati",  "script": "Gujarati",   "espeak_voice": "gu"},
    "ta": {"name": "Tamil",     "script": "Tamil",      "espeak_voice": "ta"},
    "kn": {"name": "Kannada",   "script": "Kannada",    "espeak_voice": "kn"},
    "as": {"name": "Assamese",  "script": "Bengali",    "espeak_voice": "as"},
    "or": {"name": "Odia",      "script": "Odia",       "espeak_voice": "or"},
}

# Normalize language codes: accept both "mr" and "mr_IN" etc.
LANG_ALIASES = {}
for code in SUPPORTED_LANGUAGES:
    LANG_ALIASES[code] = code
    LANG_ALIASES[f"{code}_IN"] = code
    LANG_ALIASES[code.upper()] = code
    LANG_ALIASES[f"{code.upper()}_IN"] = code


def normalize_lang(lang: str) -> str:
    """Normalize language code to short form (e.g., 'mr_IN' -> 'mr')."""
    lang = lang.strip().replace("-", "_")
    if lang in LANG_ALIASES:
        return LANG_ALIASES[lang]
    # Try prefix
    prefix = lang.split("_")[0].lower()
    if prefix in SUPPORTED_LANGUAGES:
        return prefix
    return lang


# ============================================================================
# Coqui TTS inference (PyTorch path)
# ============================================================================

def synthesize_coqui(text, language, voice_id, speed, output_path, model_dir):
    """
    Synthesize using Coqui TTS library with AI4Bharat checkpoints.

    Model directory structure expected:
        {model_dir}/{language}/fastpitch/best_model.pth
        {model_dir}/{language}/fastpitch/config.json
        {model_dir}/{language}/hifigan/best_model.pth
        {model_dir}/{language}/hifigan/config.json

    Returns (sample_rate, duration_sec).
    """
    from TTS.api import TTS

    lang_dir = os.path.join(model_dir, language)

    # Locate model files
    model_path = os.path.join(lang_dir, "fastpitch", "best_model.pth")
    config_path = os.path.join(lang_dir, "fastpitch", "config.json")
    vocoder_path = os.path.join(lang_dir, "hifigan", "best_model.pth")
    vocoder_config = os.path.join(lang_dir, "hifigan", "config.json")

    # Alternative flat layout
    if not os.path.isfile(model_path):
        model_path = os.path.join(lang_dir, "best_model.pth")
        config_path = os.path.join(lang_dir, "config.json")

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"AI4Bharat model not found at {lang_dir}")

    # Initialize TTS
    tts_kwargs = {
        "model_path": model_path,
        "config_path": config_path,
    }
    if os.path.isfile(vocoder_path):
        tts_kwargs["vocoder_path"] = vocoder_path
        tts_kwargs["vocoder_config_path"] = vocoder_config

    tts = TTS(**tts_kwargs)

    # Synthesize
    tts.tts_to_file(text=text, file_path=output_path, speed=speed)

    # Read back to get duration
    sr, duration = _get_wav_info(output_path)
    return sr, duration


# ============================================================================
# ONNX Runtime inference path (preferred for production)
# ============================================================================

def synthesize_onnx(text, language, voice_id, speed, output_path, model_dir):
    """
    Synthesize using pre-exported ONNX models (FastPitch + HiFi-GAN).

    Model files expected:
        {model_dir}/{language}/fastpitch.onnx
        {model_dir}/{language}/hifigan.onnx
        {model_dir}/{language}/config.json       (phoneme vocab + audio config)

    The pipeline:
        text -> phonemize (espeak-ng) -> FastPitch ONNX -> mel spectrogram
        mel spectrogram -> HiFi-GAN ONNX -> audio waveform

    Returns (sample_rate, duration_sec).
    """
    import onnxruntime as ort

    lang_dir = os.path.join(model_dir, language)
    fp_path = os.path.join(lang_dir, "fastpitch.onnx")
    hg_path = os.path.join(lang_dir, "hifigan.onnx")
    cfg_path = os.path.join(lang_dir, "config.json")

    if not os.path.isfile(fp_path):
        raise FileNotFoundError(f"ONNX FastPitch model not found: {fp_path}")
    if not os.path.isfile(hg_path):
        raise FileNotFoundError(f"ONNX HiFi-GAN model not found: {hg_path}")

    # Load config
    config = {}
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    sample_rate = config.get("audio", {}).get("sample_rate", 22050)
    phoneme_to_id = config.get("phoneme_to_id", {})

    # Phonemize text using espeak-ng
    phoneme_ids = _phonemize_text(text, language, phoneme_to_id)
    if not phoneme_ids:
        raise RuntimeError(f"Phonemization failed for language '{language}'")

    # Create ONNX sessions with CPU provider
    sess_opts = ort.SessionOptions()
    sess_opts.inter_op_num_threads = 1
    sess_opts.intra_op_num_threads = 4
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    fp_session = ort.InferenceSession(fp_path, sess_opts, providers=["CPUExecutionProvider"])
    hg_session = ort.InferenceSession(hg_path, sess_opts, providers=["CPUExecutionProvider"])

    # Run FastPitch: phoneme_ids -> mel spectrogram
    input_ids = np.array([phoneme_ids], dtype=np.int64)
    input_lengths = np.array([len(phoneme_ids)], dtype=np.int64)

    # Duration/pace scaling
    pace = np.array([1.0 / max(speed, 0.1)], dtype=np.float32)

    fp_inputs = {"input": input_ids, "input_lengths": input_lengths}
    # Add pace if the model accepts it
    fp_input_names = [inp.name for inp in fp_session.get_inputs()]
    if "pace" in fp_input_names:
        fp_inputs["pace"] = pace

    fp_outputs = fp_session.run(None, fp_inputs)
    mel = fp_outputs[0]  # [batch, n_mels, time]

    # Run HiFi-GAN: mel -> waveform
    hg_outputs = hg_session.run(None, {"mel": mel})
    audio = hg_outputs[0].squeeze()  # [samples]

    # Apply speed via resampling if pace wasn't handled by model
    if "pace" not in fp_input_names and abs(speed - 1.0) > 0.05:
        audio = _adjust_speed_resample(audio, speed)

    # Normalize
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio)) * 0.95

    # Write WAV
    _write_wav(output_path, audio, sample_rate)

    duration = len(audio) / sample_rate
    return sample_rate, duration


# ============================================================================
# Helper functions
# ============================================================================

def _phonemize_text(text, language, phoneme_to_id=None):
    """Convert text to phoneme IDs using espeak-ng."""
    import subprocess

    espeak_voice = SUPPORTED_LANGUAGES.get(language, {}).get("espeak_voice", language)

    try:
        result = subprocess.run(
            ["espeak-ng", "--ipa", "-q", "-v", espeak_voice, text],
            capture_output=True, text=True, timeout=10
        )
        phonemes = result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        # Try espeak (without -ng)
        try:
            result = subprocess.run(
                ["espeak", "--ipa", "-q", "-v", espeak_voice, text],
                capture_output=True, text=True, timeout=10
            )
            phonemes = result.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []

    if not phonemes:
        return []

    # Convert phonemes to IDs
    if phoneme_to_id:
        # Use provided vocabulary
        ids = []
        for p in phonemes:
            if p in phoneme_to_id:
                ids.append(phoneme_to_id[p])
            elif p.strip():
                # Unknown phoneme — use a default
                ids.append(phoneme_to_id.get("<unk>", 0))
        return ids
    else:
        # Return character ordinals as fallback (model-specific mapping needed)
        return [ord(c) for c in phonemes if c.strip()]


def _adjust_speed_resample(audio, speed):
    """Adjust audio speed via linear interpolation (simple time-stretch)."""
    if abs(speed - 1.0) < 0.05:
        return audio

    old_length = len(audio)
    new_length = int(old_length / speed)
    if new_length < 1:
        return audio

    old_indices = np.linspace(0, old_length - 1, new_length)
    new_audio = np.interp(old_indices, np.arange(old_length), audio).astype(np.float32)
    return new_audio


def _write_wav(path, audio, sample_rate):
    """Write a mono 16-bit WAV file."""
    audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    data_bytes = audio_int16.tobytes()

    with open(path, "wb") as f:
        # RIFF header
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(data_bytes)))
        f.write(b"WAVE")
        # fmt chunk
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))        # chunk size
        f.write(struct.pack("<H", 1))         # PCM
        f.write(struct.pack("<H", 1))         # mono
        f.write(struct.pack("<I", sample_rate))
        f.write(struct.pack("<I", sample_rate * 2))  # byte rate
        f.write(struct.pack("<H", 2))         # block align
        f.write(struct.pack("<H", 16))        # bits per sample
        # data chunk
        f.write(b"data")
        f.write(struct.pack("<I", len(data_bytes)))
        f.write(data_bytes)


def _get_wav_info(path):
    """Read WAV file sample rate and duration."""
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 44:
        return 22050, 0.0

    sr = struct.unpack_from("<I", data, 24)[0]
    # Find data chunk
    pos = 12
    while pos < len(data) - 8:
        chunk_id = data[pos:pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        if chunk_id == b"data":
            n_samples = chunk_size // 2  # 16-bit mono
            return sr, n_samples / sr
        pos += 8 + chunk_size
        if pos % 2:
            pos += 1

    return sr, 0.0


# ============================================================================
# Main entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="AI4Bharat Indic-TTS inference",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--language", "-l", required=True,
                        help="Language code (mr, bn, gu, ta, kn, as, or)")
    parser.add_argument("--output", "-o", required=True,
                        help="Output WAV file path")
    parser.add_argument("--text", "-t", default=None,
                        help="Text to synthesize (reads from stdin if not provided)")
    parser.add_argument("--speed", "-s", type=float, default=1.0,
                        help="Speech speed (0.25-4.0, default: 1.0)")
    parser.add_argument("--voice", "-v", default="male",
                        help="Voice gender: male or female (default: male)")
    parser.add_argument("--model-dir", default=None,
                        help="Model directory (default: auto-detect)")
    parser.add_argument("--prefer-onnx", action="store_true", default=True,
                        help="Prefer ONNX models over PyTorch (default: true)")
    parser.add_argument("--sample-rate", type=int, default=22050,
                        help="Output sample rate (default: 22050)")

    args = parser.parse_args()

    # Normalize language
    lang = normalize_lang(args.language)
    if lang not in SUPPORTED_LANGUAGES:
        print(json.dumps({
            "status": "error",
            "error": f"Unsupported language: {args.language}. Supported: {list(SUPPORTED_LANGUAGES.keys())}"
        }), file=sys.stdout)
        sys.exit(1)

    # Get text
    text = args.text
    if text is None:
        if sys.stdin.isatty():
            print("Enter text to synthesize (Ctrl+D to end):", file=sys.stderr)
        text = sys.stdin.read().strip()

    if not text:
        print(json.dumps({"status": "error", "error": "No input text provided"}), file=sys.stdout)
        sys.exit(1)

    # Clamp speed
    speed = max(0.25, min(4.0, args.speed))

    # Resolve model directory
    model_dir = args.model_dir
    if not model_dir:
        # Auto-detect: look in common locations
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        candidates = [
            os.path.join(project_root, "models", "indic"),
            os.path.join(project_root, "models", "ai4bharat"),
            os.path.join(project_root, "data", "models", "indic"),
        ]
        for c in candidates:
            if os.path.isdir(os.path.join(c, lang)):
                model_dir = c
                break
        if not model_dir:
            model_dir = os.path.join(project_root, "models", "indic")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # Try synthesis in order: ONNX -> Coqui TTS -> error
    start_time = time.time()
    backend_used = None
    sample_rate = args.sample_rate
    duration = 0.0

    # Attempt 1: ONNX inference (fastest on CPU)
    if args.prefer_onnx:
        try:
            onnx_dir = model_dir
            fp_path = os.path.join(onnx_dir, lang, "fastpitch.onnx")
            if os.path.isfile(fp_path):
                sample_rate, duration = synthesize_onnx(
                    text, lang, args.voice, speed, args.output, onnx_dir
                )
                backend_used = "onnx"
        except Exception as e:
            print(f"ONNX inference failed, trying Coqui: {e}", file=sys.stderr)

    # Attempt 2: Coqui TTS (PyTorch)
    if backend_used is None:
        try:
            sample_rate, duration = synthesize_coqui(
                text, lang, args.voice, speed, args.output, model_dir
            )
            backend_used = "coqui"
        except ImportError:
            print("Coqui TTS not installed. Install with: pip install TTS", file=sys.stderr)
        except FileNotFoundError as e:
            print(f"Model files not found: {e}", file=sys.stderr)
        except Exception as e:
            print(f"Coqui TTS synthesis failed: {e}", file=sys.stderr)

    # If all paths failed
    if backend_used is None:
        print(json.dumps({
            "status": "error",
            "error": f"No working inference path for language '{lang}'. "
                     f"Ensure models are downloaded to {model_dir}/{lang}/"
        }), file=sys.stdout)
        sys.exit(2)

    elapsed = time.time() - start_time

    # Output JSON result
    result = {
        "status": "ok",
        "sample_rate": sample_rate,
        "duration_sec": round(duration, 3),
        "backend": backend_used,
        "language": lang,
        "speed": speed,
        "elapsed_sec": round(elapsed, 3),
        "output": args.output,
    }
    print(json.dumps(result), file=sys.stdout)


if __name__ == "__main__":
    main()
