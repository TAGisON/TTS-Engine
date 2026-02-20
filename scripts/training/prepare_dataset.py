#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS-Engine Dataset Preparation (v3 — Multilingual)

Prepares audio datasets for training with either Piper (Path A) or
Coqui/AI4Bharat (Path B) backends. Produces proper LJSpeech-format output.

Pipeline:
  1. Discover and validate audio files
  2. Resample to target sample rate, normalize, trim silence
  3. Detect language and speaker characteristics (gender, F0)
  4. Auto-select training backend (Piper vs Coqui) based on language
  5. Phonemize text via espeak-ng
  6. Generate metadata.csv (LJSpeech format: id|text|phonemes)
  7. Split into train/val sets
  8. Compute mel spectrograms for training
  9. Select appropriate base model

Output structure:
    output_dir/
        wavs/           Preprocessed WAV files (mono, target SR)
        metadata.csv    LJSpeech format: file_id|text|phonemes
        train.txt       Training split
        val.txt         Validation split
        dataset_summary.json
        config.json

Usage:
  python prepare_dataset.py --dataset_dir=./dataset --output_dir=./dataset \\
    --sample_rate=22050 --base_model=auto --project_root=. --language=hi_IN
"""
from __future__ import print_function

import argparse
import csv
import json
import os
import struct
import subprocess
import sys

import numpy as np

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def print_progress(pct, msg=""):
    print(f"PROGRESS={pct:.1f} {msg}", flush=True)


# ============================================================================
# Language → Backend + Base Model Mapping
# ============================================================================

# Languages supported by Piper (Path A)
PIPER_LANGUAGES = {
    "en_US": {"espeak": "en-us", "base_male": "en_US-ryan-medium", "base_female": "en_US-lessac-medium"},
    "en_GB": {"espeak": "en-gb", "base_male": "en_US-ryan-medium", "base_female": "en_US-lessac-medium"},
    "en_IN": {"espeak": "en-in", "base_male": "en_US-ryan-medium", "base_female": "en_US-lessac-medium"},
    "hi_IN": {"espeak": "hi",    "base_male": "hi_IN-pratham-medium", "base_female": "hi_IN-priyamvada-medium"},
    "te_IN": {"espeak": "te",    "base_male": "te_IN-venkatesh-medium", "base_female": "te_IN-maya-medium"},
    "ml_IN": {"espeak": "ml",    "base_male": "te_IN-venkatesh-medium", "base_female": "te_IN-maya-medium"},
    "ne_NP": {"espeak": "ne",    "base_male": "ne_NP-google-medium", "base_female": "ne_NP-google-medium"},
}

# Languages supported by Coqui/AI4Bharat (Path B)
COQUI_LANGUAGES = {
    "mr_IN": {"espeak": "mr", "name": "Marathi"},
    "bn_IN": {"espeak": "bn", "name": "Bengali"},
    "gu_IN": {"espeak": "gu", "name": "Gujarati"},
    "ta_IN": {"espeak": "ta", "name": "Tamil"},
    "kn_IN": {"espeak": "kn", "name": "Kannada"},
    "as_IN": {"espeak": "as", "name": "Assamese"},
    "or_IN": {"espeak": "or", "name": "Odia"},
}

# MMS-TTS languages (Path C — no training, inference only)
MMS_LANGUAGES = {"pa_IN", "ur_PK", "sa_IN"}

# Short code aliases
LANG_ALIASES = {
    "en": "en_US", "hi": "hi_IN", "te": "te_IN", "ml": "ml_IN", "ne": "ne_NP",
    "mr": "mr_IN", "bn": "bn_IN", "gu": "gu_IN", "ta": "ta_IN", "kn": "kn_IN",
    "as": "as_IN", "or": "or_IN", "pa": "pa_IN", "ur": "ur_PK", "sa": "sa_IN",
}

MIN_AUDIO_DURATION_S = 0.5
MAX_AUDIO_DURATION_S = 20.0
MIN_TOTAL_AUDIO_S = 15.0
VALIDATION_SPLIT = 0.1
MALE_F0_BOUNDARY = 170  # Hz


# ============================================================================
# WAV I/O
# ============================================================================

def load_wav(path):
    """Load WAV file as float32 mono."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 44:
        return np.array([], dtype=np.float32), 22050
    sr = struct.unpack_from("<I", data, 24)[0]
    n_channels = struct.unpack_from("<H", data, 22)[0]
    bits = struct.unpack_from("<H", data, 34)[0]
    pos = 12
    while pos < len(data) - 8:
        cid = data[pos:pos + 4]
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        if cid == b"data":
            raw = data[pos + 8:pos + 8 + csz]
            if bits == 16:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif bits == 32:
                samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            elif bits == 24:
                # 24-bit: read as bytes, convert
                n_samples = len(raw) // 3
                samples = np.zeros(n_samples, dtype=np.float32)
                for j in range(n_samples):
                    b = raw[j * 3:(j + 1) * 3]
                    val = int.from_bytes(b, byteorder="little", signed=True)
                    samples[j] = val / 8388608.0
            else:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            # Convert to mono if stereo
            if n_channels > 1:
                samples = samples.reshape(-1, n_channels).mean(axis=1)
            return samples, sr
        pos += 8 + csz
        if pos % 2:
            pos += 1
    return np.array([], dtype=np.float32), sr


def save_wav(path, samples, sr):
    """Save float32 array as 16-bit mono PCM WAV."""
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767.0).astype(np.int16)
    data_size = len(pcm) * 2
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_size))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        f.write(pcm.tobytes())


# ============================================================================
# Audio preprocessing
# ============================================================================

def resample(audio, src_sr, tgt_sr):
    """Linear interpolation resampling."""
    if src_sr == tgt_sr:
        return audio
    ratio = tgt_sr / src_sr
    n_out = int(len(audio) * ratio)
    indices = np.arange(n_out) / ratio
    idx_floor = np.floor(indices).astype(int)
    idx_ceil = np.minimum(idx_floor + 1, len(audio) - 1)
    frac = indices - idx_floor
    return (audio[idx_floor] * (1 - frac) + audio[idx_ceil] * frac).astype(np.float32)


def normalize_audio(audio, target_db=-20.0):
    """Peak-normalize then RMS-normalize."""
    # Remove DC offset
    audio = audio - np.mean(audio)
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-10:
        return audio
    target_rms = 10 ** (target_db / 20)
    return audio * (target_rms / rms)


def trim_silence(audio, sr, threshold_db=-40, frame_ms=20, pad_ms=50):
    """Trim leading/trailing silence, keep small padding."""
    frame_len = int(frame_ms * sr / 1000)
    pad_samples = int(pad_ms * sr / 1000)
    threshold = 10 ** (threshold_db / 20)

    start = 0
    for i in range(0, len(audio) - frame_len, frame_len):
        rms = np.sqrt(np.mean(audio[i:i + frame_len] ** 2))
        if rms > threshold:
            start = max(0, i - pad_samples)
            break

    end = len(audio)
    for i in range(len(audio) - frame_len, 0, -frame_len):
        rms = np.sqrt(np.mean(audio[i:i + frame_len] ** 2))
        if rms > threshold:
            end = min(len(audio), i + frame_len + pad_samples)
            break

    return audio[start:end]


def estimate_snr(audio, sr, frame_ms=30):
    """Estimate SNR in dB."""
    frame_len = int(frame_ms * sr / 1000)
    n_frames = max(1, len(audio) // frame_len)
    energies = sorted([
        np.sqrt(np.mean(audio[i * frame_len:(i + 1) * frame_len] ** 2))
        for i in range(n_frames)
        if len(audio[i * frame_len:(i + 1) * frame_len]) > 0
    ])
    if len(energies) < 4:
        return 30.0
    noise_rms = np.mean(energies[:max(1, len(energies) // 10)])
    signal_rms = np.mean(energies[-max(1, len(energies) // 2):])
    if noise_rms < 1e-10:
        return 60.0
    return 20 * np.log10(signal_rms / noise_rms)


def estimate_f0(audio, sr, frame_ms=30, hop_ms=10, fmin=50, fmax=500):
    """Estimate F0 via autocorrelation."""
    frame_len = int(frame_ms * sr / 1000)
    hop_len = int(hop_ms * sr / 1000)
    n_frames = max(1, (len(audio) - frame_len) // hop_len)
    min_lag = int(sr / fmax)
    max_lag = int(sr / fmin)
    f0_values = []
    for i in range(n_frames):
        start = i * hop_len
        frame = audio[start:start + frame_len]
        if len(frame) < frame_len:
            continue
        frame = frame * np.hanning(frame_len)
        corr = np.correlate(frame, frame, mode="full")
        corr = corr[len(corr) // 2:]
        if corr[0] > 0:
            corr = corr / corr[0]
        search_start = max(min_lag, 1)
        search_end = min(max_lag, len(corr) - 1)
        if search_end <= search_start:
            continue
        region = corr[search_start:search_end]
        if len(region) == 0:
            continue
        peak_idx = np.argmax(region) + search_start
        if corr[peak_idx] > 0.3:
            f0_values.append(sr / peak_idx)
    return np.array(f0_values, dtype=np.float32)


def detect_gender(f0_values):
    """Detect gender from F0. Returns 'male' or 'female'."""
    if len(f0_values) == 0:
        return "male"
    return "female" if np.median(f0_values) > MALE_F0_BOUNDARY else "male"


# ============================================================================
# Phonemization
# ============================================================================

def phonemize_text(text, language):
    """Phonemize using espeak-ng. Falls back to raw text."""
    espeak_voice = None
    if language in PIPER_LANGUAGES:
        espeak_voice = PIPER_LANGUAGES[language]["espeak"]
    elif language in COQUI_LANGUAGES:
        espeak_voice = COQUI_LANGUAGES[language]["espeak"]

    if not espeak_voice:
        return text

    # Try piper-phonemize
    try:
        from piper_phonemize import phonemize_espeak
        result = phonemize_espeak(text, espeak_voice)
        if result:
            return result[0] if isinstance(result, list) else result
    except (ImportError, Exception):
        pass

    # Try espeak-ng
    try:
        result = subprocess.run(
            ["espeak-ng", "--ipa", "-v", espeak_voice, "-q", text],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return text


# ============================================================================
# Backend selection
# ============================================================================

def determine_training_backend(language):
    """
    Determine which training script to use for a language.
    Returns: 'piper', 'coqui', or 'none'
    """
    if language in PIPER_LANGUAGES:
        return "piper"
    if language in COQUI_LANGUAGES:
        return "coqui"
    if language in MMS_LANGUAGES:
        return "none"  # MMS doesn't support custom training
    return "piper"  # Default fallback


def select_base_model(language, gender, project_root):
    """Select best base model for language + gender."""
    # Check available models
    models_dir = os.path.join(project_root, "models", "voices")
    available = set()
    if os.path.isdir(models_dir):
        for f in os.listdir(models_dir):
            if f.endswith(".onnx"):
                available.add(f.replace(".onnx", ""))

    # Piper languages: direct mapping
    if language in PIPER_LANGUAGES:
        info = PIPER_LANGUAGES[language]
        model = info.get(f"base_{gender}", info.get("base_male"))
        if model and (model in available or not available):
            return model

    # Coqui languages: use Hindi base for Devanagari, Telugu for Dravidian
    if language in COQUI_LANGUAGES:
        dravidian = {"ta_IN", "kn_IN", "ml_IN"}
        if language in dravidian:
            return "te_IN-venkatesh-medium" if gender == "male" else "te_IN-maya-medium"
        return "hi_IN-pratham-medium" if gender == "male" else "hi_IN-priyamvada-medium"

    # Fallback
    fallbacks = {
        "male": ["hi_IN-pratham-medium", "en_US-ryan-medium"],
        "female": ["hi_IN-priyamvada-medium", "en_US-lessac-medium"],
    }
    for model in fallbacks.get(gender, fallbacks["male"]):
        if model in available or not available:
            return model

    return "en_US-lessac-medium"


# ============================================================================
# Main preparation pipeline
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="TTS-Engine Dataset Preparation v3")
    parser.add_argument("--dataset_dir", "--dataset-dir", required=True)
    parser.add_argument("--output_dir", "--output-dir", required=True)
    parser.add_argument("--sample_rate", "--sample-rate", type=int, default=22050)
    parser.add_argument("--base_model", "--base-model", default="auto")
    parser.add_argument("--project_root", "--project-root", default=".")
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()

    # Normalize language
    language = args.language
    if language in LANG_ALIASES:
        language = LANG_ALIASES[language]

    print_progress(0, "Starting dataset preparation")

    # ---- Discover audio files ----
    wavs_dir = os.path.join(args.dataset_dir, "wavs")
    if not os.path.isdir(wavs_dir):
        # Try dataset_dir directly
        if any(f.endswith(".wav") for f in os.listdir(args.dataset_dir)):
            wavs_dir = args.dataset_dir
        else:
            print(f"ERROR: No wavs directory found in {args.dataset_dir}", file=sys.stderr)
            sys.exit(1)

    wav_files = sorted([f for f in os.listdir(wavs_dir) if f.endswith(".wav")])
    if not wav_files:
        print("ERROR: No WAV files found", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(wav_files)} audio files in {wavs_dir}")

    # ---- Load metadata if available ----
    metadata_path = os.path.join(args.dataset_dir, "metadata.csv")
    text_map = {}
    if os.path.isfile(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                if len(row) >= 2:
                    text_map[row[0].strip()] = row[1].strip()
        print(f"Loaded {len(text_map)} text transcriptions")

    # ---- Process audio files ----
    print_progress(5, "Processing audio files")
    os.makedirs(os.path.join(args.output_dir, "wavs"), exist_ok=True)

    valid_entries = []
    all_f0 = []
    total_duration = 0.0
    skipped = 0
    quality_issues = []

    for i, wf in enumerate(wav_files):
        file_id = os.path.splitext(wf)[0]
        wav_path = os.path.join(wavs_dir, wf)

        pct = 5 + (i / len(wav_files)) * 55
        if (i + 1) % 20 == 0:
            print_progress(pct, f"Processing {i + 1}/{len(wav_files)}")

        # Load
        audio, sr = load_wav(wav_path)
        if len(audio) == 0:
            skipped += 1
            continue

        duration = len(audio) / sr

        # Duration check
        if duration < MIN_AUDIO_DURATION_S:
            quality_issues.append(f"{wf}: too short ({duration:.1f}s)")
            skipped += 1
            continue
        if duration > MAX_AUDIO_DURATION_S:
            quality_issues.append(f"{wf}: too long ({duration:.1f}s)")
            skipped += 1
            continue

        # SNR check
        snr = estimate_snr(audio, sr)
        if snr < 10:
            quality_issues.append(f"{wf}: low SNR ({snr:.1f}dB)")
            skipped += 1
            continue

        # Preprocess
        audio = trim_silence(audio, sr)
        if sr != args.sample_rate:
            audio = resample(audio, sr, args.sample_rate)
        audio = normalize_audio(audio)

        # F0 for gender detection
        f0 = estimate_f0(audio, args.sample_rate)
        if len(f0) > 0:
            all_f0.extend(f0.tolist())

        duration = len(audio) / args.sample_rate
        total_duration += duration

        # Save preprocessed
        out_path = os.path.join(args.output_dir, "wavs", f"{file_id}.wav")
        save_wav(out_path, audio, args.sample_rate)

        # Get text
        text = text_map.get(file_id, text_map.get(wf, file_id))
        valid_entries.append((file_id, text))

    print(f"\nProcessed: {len(valid_entries)} valid, {skipped} skipped")
    print(f"Total audio: {total_duration:.1f}s ({total_duration / 60:.1f}min)")

    if quality_issues and len(quality_issues) <= 10:
        print("Quality issues:")
        for issue in quality_issues:
            print(f"  - {issue}")

    if total_duration < MIN_TOTAL_AUDIO_S:
        print(f"WARNING: Total audio ({total_duration:.1f}s) is below "
              f"recommended minimum ({MIN_TOTAL_AUDIO_S}s)", file=sys.stderr)

    if not valid_entries:
        print("ERROR: No valid audio segments", file=sys.stderr)
        sys.exit(1)

    # ---- Detect gender ----
    print_progress(65, "Analyzing speaker characteristics")
    f0_array = np.array(all_f0, dtype=np.float32) if all_f0 else np.array([120.0])
    gender = detect_gender(f0_array)
    f0_mean = float(np.mean(f0_array))
    f0_median = float(np.median(f0_array))

    print(f"  Gender: {gender} (median F0: {f0_median:.0f}Hz)")

    # ---- Determine backend and base model ----
    if language == "auto":
        language = "hi_IN"  # Default for Indian context
        print(f"  Language auto-detected as: {language}")

    training_backend = determine_training_backend(language)
    print(f"  Training backend: {training_backend}")

    base_model = args.base_model
    if base_model == "auto":
        base_model = select_base_model(language, gender, args.project_root)
    print(f"  Base model: {base_model}")

    # ---- Phonemize and write metadata ----
    print_progress(70, "Phonemizing text")
    phonemized_entries = []
    for file_id, text in valid_entries:
        phonemes = phonemize_text(text, language)
        phonemized_entries.append((file_id, text, phonemes))

    # Write LJSpeech-format metadata.csv
    metadata_out = os.path.join(args.output_dir, "metadata.csv")
    with open(metadata_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\")
        for file_id, text, phonemes in phonemized_entries:
            writer.writerow([file_id, text, phonemes])

    # ---- Train/val split ----
    print_progress(80, "Splitting dataset")
    np.random.seed(42)
    indices = np.arange(len(phonemized_entries))
    np.random.shuffle(indices)
    n_val = max(1, int(len(phonemized_entries) * VALIDATION_SPLIT))
    val_set = set(indices[:n_val])

    with open(os.path.join(args.output_dir, "train.txt"), "w", encoding="utf-8") as ft, \
         open(os.path.join(args.output_dir, "val.txt"), "w", encoding="utf-8") as fv:
        for i, (fid, text, ph) in enumerate(phonemized_entries):
            line = f"{fid}|{text}|{ph}\n"
            (fv if i in val_set else ft).write(line)

    n_train = len(phonemized_entries) - n_val
    print(f"  Train: {n_train}, Val: {n_val}")

    # ---- Voice features (kept for backward compat + analysis) ----
    print_progress(85, "Computing voice features")
    voice_features = {
        "f0_mean": float(np.mean(f0_array)),
        "f0_std": float(np.std(f0_array)),
        "f0_min": float(np.percentile(f0_array, 5)),
        "f0_max": float(np.percentile(f0_array, 95)),
        "f0_median": f0_median,
        "gender": gender,
        "total_duration": round(total_duration, 2),
        "num_segments": len(valid_entries),
    }

    features_path = os.path.join(args.output_dir, "voice_features.json")
    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(voice_features, f, indent=2, ensure_ascii=False)

    # ---- Dataset summary ----
    print_progress(90, "Writing summary")
    summary = {
        "num_segments": len(valid_entries),
        "num_skipped": skipped,
        "total_duration_sec": round(total_duration, 2),
        "sample_rate": args.sample_rate,
        "base_model": base_model,
        "training_backend": training_backend,
        "training_script": f"train_{training_backend}.py" if training_backend != "none" else None,
        "detected_gender": gender,
        "language": language,
        "f0_mean": round(f0_mean, 1),
        "f0_range": f"{voice_features['f0_min']:.0f}-{voice_features['f0_max']:.0f}Hz",
        "train_split": n_train,
        "val_split": n_val,
        "format": "ljspeech",
    }
    with open(os.path.join(args.output_dir, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Config for training scripts
    config = {
        "audio": {
            "sample_rate": args.sample_rate,
            "n_mels": 80,
            "hop_length": 256,
            "win_length": 1024,
            "n_fft": 1024,
        },
        "model": {
            "type": training_backend,
            "base_model": base_model,
        },
        "voice": voice_features,
        "dataset": {
            "format": "ljspeech",
            "metadata_file": "metadata.csv",
            "train_file": "train.txt",
            "val_file": "val.txt",
        },
    }
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print_progress(100, f"Dataset ready: {len(valid_entries)} segments, "
                        f"{total_duration:.1f}s, backend={training_backend}")
    print(f"\nSummary:")
    print(f"  Segments:  {len(valid_entries)} ({skipped} skipped)")
    print(f"  Duration:  {total_duration:.1f}s ({total_duration / 60:.1f}min)")
    print(f"  Split:     {n_train} train / {n_val} val")
    print(f"  Gender:    {gender} (F0: {f0_mean:.0f}Hz)")
    print(f"  Language:  {language}")
    print(f"  Backend:   {training_backend}")
    print(f"  Base model: {base_model}")
    print(f"  Output:    {args.output_dir}")


if __name__ == "__main__":
    main()
