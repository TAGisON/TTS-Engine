#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Meta MMS-TTS inference script for Punjabi, Urdu, and Sanskrit.

Uses HuggingFace transformers VITS models from Meta's Massively Multilingual
Speech project. Supports both HuggingFace transformers (PyTorch) and
pre-exported ONNX inference paths.

Supported languages:
    pa / pa_IN — Punjabi (ਪੰਜਾਬੀ)
    ur / ur_PK — Urdu (اردو)
    sa / sa_IN — Sanskrit (संस्कृतम्)

Usage:
    echo "ਸਤ ਸ੍ਰੀ ਅਕਾਲ" | python mms_tts.py --language pa --output output.wav --speed 1.0
    python mms_tts.py --language ur --text "السلام علیکم" --output output.wav
    python mms_tts.py --language sa --text "नमस्ते" --output output.wav --voice female

Exit codes:
    0 — success
    1 — invalid arguments / missing dependencies
    2 — model not found / download failed
    3 — synthesis failed

Output (stdout JSON):
    {"status": "ok", "sample_rate": 16000, "duration_sec": 1.23, "backend": "transformers"|"onnx"}
"""
from __future__ import print_function

import argparse
import json
import os
import struct
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np

# ============================================================================
# Language → HuggingFace model mapping
# ============================================================================

MODEL_MAP = {
    "pa": "facebook/mms-tts-pan",                # Punjabi
    "ur": "facebook/mms-tts-urd-script_arabic",   # Urdu
    # "sa" — Sanskrit: no MMS model available on HuggingFace.
    "mr": "facebook/mms-tts-mar",                # Marathi
    "bn": "facebook/mms-tts-ben",                # Bengali
    "gu": "facebook/mms-tts-guj",                # Gujarati
    "ta": "facebook/mms-tts-tam",                # Tamil
    "kn": "facebook/mms-tts-kan",                # Kannada
    "as": "facebook/mms-tts-asm",                # Assamese
    "or": "facebook/mms-tts-ory",                # Odia
}

LANGUAGE_NAMES = {
    "pa": "Punjabi",
    "ur": "Urdu",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "ta": "Tamil",
    "kn": "Kannada",
    "as": "Assamese",
    "or": "Odia",
}

# ISO 639 aliases
LANG_ALIASES = {
    "pa": "pa", "pa_IN": "pa", "pan": "pa", "PA": "pa",
    "ur": "ur", "ur_PK": "ur", "urd": "ur", "UR": "ur",
    "mr": "mr", "mr_IN": "mr", "mar": "mr", "MR": "mr",
    "bn": "bn", "bn_IN": "bn", "ben": "bn", "BN": "bn",
    "gu": "gu", "gu_IN": "gu", "guj": "gu", "GU": "gu",
    "ta": "ta", "ta_IN": "ta", "tam": "ta", "TA": "ta",
    "kn": "kn", "kn_IN": "kn", "kan": "kn", "KN": "kn",
    "as": "as", "as_IN": "as", "asm": "as", "AS": "as",
    "or": "or", "or_IN": "or", "ory": "or", "OR": "or",
}


def normalize_lang(lang: str) -> str:
    """Normalize language code to short form."""
    lang = lang.strip().replace("-", "_")
    if lang in LANG_ALIASES:
        return LANG_ALIASES[lang]
    prefix = lang.split("_")[0].lower()
    if prefix in MODEL_MAP:
        return prefix
    return lang


# ============================================================================
# HuggingFace Transformers inference (PyTorch)
# ============================================================================

def synthesize_transformers(text, language, speed, output_path, cache_dir=None):
    """
    Synthesize using HuggingFace transformers VitsModel.

    Downloads model on first use (~30-50MB per language).
    Returns (sample_rate, duration_sec).
    """
    from transformers import VitsModel, AutoTokenizer
    import torch

    model_name = MODEL_MAP[language]

    load_kwargs = {}
    if cache_dir:
        load_kwargs["cache_dir"] = cache_dir

    # Load model and tokenizer
    print(f"Loading model: {model_name}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
    model = VitsModel.from_pretrained(model_name, **load_kwargs)
    model.eval()

    # Tokenize
    inputs = tokenizer(text, return_tensors="pt")

    # Synthesize
    with torch.no_grad():
        output = model(**inputs, speaking_rate=speed)

    waveform = output.waveform[0].numpy()
    sample_rate = model.config.sampling_rate

    # Write WAV
    _write_wav(output_path, waveform, sample_rate)

    duration = len(waveform) / sample_rate
    return sample_rate, duration


# ============================================================================
# ONNX Runtime inference (preferred for production)
# ============================================================================

def synthesize_onnx(text, language, speed, output_path, model_dir):
    """
    Synthesize using pre-exported ONNX VITS model.

    Model files expected:
        {model_dir}/{language}/mms_tts.onnx
        {model_dir}/{language}/tokenizer.json
        {model_dir}/{language}/config.json

    Returns (sample_rate, duration_sec).
    """
    import onnxruntime as ort

    lang_dir = os.path.join(model_dir, language)
    model_path = os.path.join(lang_dir, "mms_tts.onnx")
    tokenizer_path = os.path.join(lang_dir, "tokenizer.json")
    config_path = os.path.join(lang_dir, "config.json")

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    # Load config
    config = {}
    if os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    sample_rate = config.get("sampling_rate", 16000)

    # Load tokenizer vocabulary
    token_to_id = {}
    if os.path.isfile(tokenizer_path):
        with open(tokenizer_path, "r", encoding="utf-8") as f:
            tok_data = json.load(f)
            if "model" in tok_data and "vocab" in tok_data["model"]:
                for token, idx in tok_data["model"]["vocab"].items():
                    token_to_id[token] = idx
            elif "vocab" in tok_data:
                token_to_id = tok_data["vocab"]

    # Tokenize text
    if token_to_id:
        input_ids = [token_to_id.get(c, token_to_id.get("<unk>", 0)) for c in text]
    else:
        # Fallback: character ordinals
        input_ids = [ord(c) for c in text]

    if not input_ids:
        raise RuntimeError("Tokenization produced empty sequence")

    # Create ONNX session
    sess_opts = ort.SessionOptions()
    sess_opts.inter_op_num_threads = 1
    sess_opts.intra_op_num_threads = 4
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(model_path, sess_opts, providers=["CPUExecutionProvider"])

    # Build inputs
    input_array = np.array([input_ids], dtype=np.int64)
    input_lengths = np.array([len(input_ids)], dtype=np.int64)

    feed = {"input_ids": input_array}
    input_names = [inp.name for inp in session.get_inputs()]
    if "input_lengths" in input_names:
        feed["input_lengths"] = input_lengths
    if "speaking_rate" in input_names:
        feed["speaking_rate"] = np.array([speed], dtype=np.float32)

    # Run inference
    outputs = session.run(None, feed)
    waveform = outputs[0].squeeze()

    # Apply speed if model didn't handle it
    if "speaking_rate" not in input_names and abs(speed - 1.0) > 0.05:
        waveform = _adjust_speed(waveform, speed)

    # Normalize
    if np.max(np.abs(waveform)) > 0:
        waveform = waveform / np.max(np.abs(waveform)) * 0.95

    _write_wav(output_path, waveform, sample_rate)

    duration = len(waveform) / sample_rate
    return sample_rate, duration


# ============================================================================
# Gender transform (pitch shifting for female voice simulation)
# ============================================================================

def apply_gender_transform(audio, sample_rate, target_gender="female"):
    """
    Apply pitch shifting to simulate a different gender voice.
    MMS-TTS models are single-speaker, so we apply post-processing.

    Female: pitch up by ~50% (ratio 1.5)
    Male: no change (models default to male-like voice)
    """
    if target_gender != "female":
        return audio

    # Simple pitch shift via resampling
    # Resample down -> play at original rate = higher pitch
    ratio = 1.5  # pitch up for female
    old_length = len(audio)
    new_length = int(old_length / ratio)

    if new_length < 1:
        return audio

    # Interpolate
    old_indices = np.linspace(0, old_length - 1, new_length)
    pitched = np.interp(old_indices, np.arange(old_length), audio).astype(np.float32)

    return pitched


# ============================================================================
# Helpers
# ============================================================================

def _adjust_speed(audio, speed):
    """Adjust audio speed via interpolation."""
    if abs(speed - 1.0) < 0.05:
        return audio
    old_length = len(audio)
    new_length = int(old_length / speed)
    if new_length < 1:
        return audio
    old_indices = np.linspace(0, old_length - 1, new_length)
    return np.interp(old_indices, np.arange(old_length), audio).astype(np.float32)


def _write_wav(path, audio, sample_rate):
    """Write mono 16-bit WAV file."""
    audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    data_bytes = audio_int16.tobytes()

    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(data_bytes)))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))
        f.write(struct.pack("<H", 1))           # PCM
        f.write(struct.pack("<H", 1))           # mono
        f.write(struct.pack("<I", sample_rate))
        f.write(struct.pack("<I", sample_rate * 2))
        f.write(struct.pack("<H", 2))
        f.write(struct.pack("<H", 16))
        f.write(b"data")
        f.write(struct.pack("<I", len(data_bytes)))
        f.write(data_bytes)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MMS-TTS inference for Punjabi, Urdu, Sanskrit"
    )
    parser.add_argument("--language", "-l", required=True,
                        help="Language code (pa, ur, sa)")
    parser.add_argument("--output", "-o", required=True,
                        help="Output WAV file path")
    parser.add_argument("--text", "-t", default=None,
                        help="Text to synthesize (reads stdin if omitted)")
    parser.add_argument("--speed", "-s", type=float, default=1.0,
                        help="Speaking rate (0.25-4.0, default: 1.0)")
    parser.add_argument("--voice", "-v", default="male",
                        help="Voice gender: male or female (default: male)")
    parser.add_argument("--model-dir", default=None,
                        help="ONNX model directory (for offline mode)")
    parser.add_argument("--cache-dir", default=None,
                        help="HuggingFace cache directory")
    parser.add_argument("--prefer-onnx", action="store_true", default=True,
                        help="Prefer ONNX over transformers (default: true)")

    args = parser.parse_args()

    # Normalize language
    lang = normalize_lang(args.language)
    if lang not in MODEL_MAP:
        print(json.dumps({
            "status": "error",
            "error": f"Unsupported language: {args.language}. Supported: {list(MODEL_MAP.keys())}"
        }), file=sys.stdout)
        sys.exit(1)

    # Get text
    text = args.text
    if text is None:
        if sys.stdin.isatty():
            print("Enter text (Ctrl+D to end):", file=sys.stderr)
        text = sys.stdin.read().strip()

    if not text:
        print(json.dumps({"status": "error", "error": "No input text"}), file=sys.stdout)
        sys.exit(1)

    speed = max(0.25, min(4.0, args.speed))

    # Resolve model directory for ONNX
    model_dir = args.model_dir
    if not model_dir:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        model_dir = os.path.join(project_root, "models", "mms")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    start_time = time.time()
    backend_used = None
    sample_rate = 16000
    duration = 0.0

    # Attempt 1: ONNX inference
    if args.prefer_onnx:
        try:
            onnx_path = os.path.join(model_dir, lang, "mms_tts.onnx")
            if os.path.isfile(onnx_path):
                sample_rate, duration = synthesize_onnx(
                    text, lang, speed, args.output, model_dir
                )
                backend_used = "onnx"
        except Exception as e:
            print(f"ONNX failed, trying transformers: {e}", file=sys.stderr)

    # Attempt 2: HuggingFace transformers
    if backend_used is None:
        try:
            sample_rate, duration = synthesize_transformers(
                text, lang, speed, args.output, cache_dir=args.cache_dir
            )
            backend_used = "transformers"
        except ImportError as e:
            print(f"transformers not installed: {e}", file=sys.stderr)
        except Exception as e:
            print(f"Transformers synthesis failed: {e}", file=sys.stderr)

    if backend_used is None:
        print(json.dumps({
            "status": "error",
            "error": f"No working inference path for '{lang}'. "
                     f"Install: pip install transformers torch"
        }), file=sys.stdout)
        sys.exit(2)

    # Apply gender transform if female voice requested
    if args.voice.lower() == "female":
        try:
            audio = _read_wav_samples(args.output)
            audio = apply_gender_transform(audio, sample_rate, "female")
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio)) * 0.95
            _write_wav(args.output, audio, sample_rate)
            duration = len(audio) / sample_rate
        except Exception as e:
            print(f"Gender transform warning: {e}", file=sys.stderr)

    elapsed = time.time() - start_time

    result = {
        "status": "ok",
        "sample_rate": sample_rate,
        "duration_sec": round(duration, 3),
        "backend": backend_used,
        "language": lang,
        "voice": args.voice,
        "speed": speed,
        "elapsed_sec": round(elapsed, 3),
        "output": args.output,
    }
    print(json.dumps(result), file=sys.stdout)


def _read_wav_samples(path):
    """Read WAV file as float32 numpy array."""
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 44:
        return np.array([], dtype=np.float32)

    # Find data chunk
    pos = 12
    while pos < len(data) - 8:
        chunk_id = data[pos:pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        if chunk_id == b"data":
            raw = data[pos + 8:pos + 8 + chunk_size]
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        pos += 8 + chunk_size
        if pos % 2:
            pos += 1

    return np.array([], dtype=np.float32)


if __name__ == "__main__":
    main()
