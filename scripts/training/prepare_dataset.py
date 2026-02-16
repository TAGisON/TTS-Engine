#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS-Engine Voice Training - Dataset Preparation (v2)
Prepares preprocessed audio for voice adaptation training:
  1. Load WAV segments from preprocess step
  2. Compute comprehensive voice features (F0, formants, MFCCs, spectral envelope)
  3. Build voice feature dataset for the trainer
  4. Select best base model for the detected language

Usage:
  python prepare_dataset.py --dataset_dir=./dataset --output_dir=./dataset \
    --sample_rate=22050 --base_model=auto --project_root=.
"""
from __future__ import print_function
import argparse
import json
import os
import struct
import sys
import numpy as np
from pathlib import Path

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


def print_progress(pct, msg=""):
    print("PROGRESS={:.1f} {}".format(pct, msg), flush=True)


# ======== Indian Language Base Model Map ========
# Maps language/script to best available Piper base model
BASE_MODEL_MAP = {
    # Hindi models (Devanagari script)
    "hi":      {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},
    "hi_IN":   {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},
    # Telugu models
    "te":      {"male": "te_IN-venkatesh-medium",  "female": "te_IN-maya-medium"},
    "te_IN":   {"male": "te_IN-venkatesh-medium",  "female": "te_IN-maya-medium"},
    # English (Indian accent)
    "en":      {"male": "en_US-ryan-medium",       "female": "en_US-lessac-medium"},
    "en_IN":   {"male": "en_US-ryan-medium",       "female": "en_US-lessac-medium"},
    "en_US":   {"male": "en_US-ryan-medium",       "female": "en_US-lessac-medium"},
    # Languages that share Devanagari/similar script -> use Hindi models
    "mr":      {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},  # Marathi
    "mr_IN":   {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},
    "ne":      {"male": "ne_NP-google-medium",     "female": "ne_NP-google-medium"},      # Nepali
    "ne_NP":   {"male": "ne_NP-google-medium",     "female": "ne_NP-google-medium"},
    "gu":      {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},  # Gujarati
    "gu_IN":   {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},
    "bn":      {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},  # Bengali
    "bn_IN":   {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},
    "pa":      {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},  # Punjabi
    "pa_IN":   {"male": "hi_IN-pratham-medium",    "female": "hi_IN-priyamvada-medium"},
    # Dravidian without dedicated models -> use Telugu
    "ta":      {"male": "te_IN-venkatesh-medium",  "female": "te_IN-maya-medium"},        # Tamil
    "ta_IN":   {"male": "te_IN-venkatesh-medium",  "female": "te_IN-maya-medium"},
    "kn":      {"male": "te_IN-venkatesh-medium",  "female": "te_IN-maya-medium"},        # Kannada
    "kn_IN":   {"male": "te_IN-venkatesh-medium",  "female": "te_IN-maya-medium"},
    "ml":      {"male": "te_IN-venkatesh-medium",  "female": "te_IN-maya-medium"},        # Malayalam
    "ml_IN":   {"male": "te_IN-venkatesh-medium",  "female": "te_IN-maya-medium"},
}

# Typical F0 ranges for gender detection (Hz)
MALE_F0_RANGE = (75, 180)
FEMALE_F0_RANGE = (165, 300)


def load_wav(path):
    """Load WAV file as float32 numpy array."""
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) < 44:
        return np.array([], dtype=np.float32), 22050
    sr = struct.unpack_from('<I', data, 24)[0]
    pos = 12
    while pos < len(data) - 8:
        cid = data[pos:pos + 4]
        csz = struct.unpack_from('<I', data, pos + 4)[0]
        if cid == b'data':
            raw = data[pos + 8:pos + 8 + csz]
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, sr
        pos += 8 + csz
        if pos % 2:
            pos += 1
    return np.array([], dtype=np.float32), sr


def estimate_f0(audio, sr, frame_ms=30, hop_ms=10, fmin=50, fmax=500):
    """Estimate fundamental frequency using autocorrelation method."""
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

        # Windowed frame
        frame = frame * np.hanning(frame_len)

        # Autocorrelation
        corr = np.correlate(frame, frame, mode='full')
        corr = corr[len(corr) // 2:]  # Keep positive lags only

        # Normalize
        if corr[0] > 0:
            corr = corr / corr[0]

        # Find peak in valid F0 range
        search_start = max(min_lag, 1)
        search_end = min(max_lag, len(corr) - 1)
        if search_end <= search_start:
            continue

        region = corr[search_start:search_end]
        if len(region) == 0:
            continue

        peak_idx = np.argmax(region) + search_start
        peak_val = corr[peak_idx]

        # Only accept strong periodic signals
        if peak_val > 0.3:
            f0 = sr / peak_idx
            f0_values.append(f0)

    return np.array(f0_values, dtype=np.float32)


def compute_mfcc(audio, sr, n_mfcc=13, n_fft=1024, hop=256, n_mels=80):
    """Compute MFCCs using numpy."""
    # Pre-emphasis
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
    # Pad
    pad = n_fft // 2
    audio = np.pad(audio, (pad, pad), mode='reflect')
    n_frames = max(1, (len(audio) - n_fft) // hop)
    window = np.hanning(n_fft).astype(np.float32)

    # STFT magnitude
    mag = np.zeros((n_frames, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_frames):
        s = i * hop
        frame = audio[s:s + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        fft = np.fft.rfft(frame * window)
        mag[i] = np.abs(fft) ** 2

    # Mel filterbank
    mel_fb = _mel_filterbank(sr, n_fft, n_mels, 0, sr // 2)
    mel_spec = np.dot(mag, mel_fb.T)
    mel_spec = np.log(np.maximum(mel_spec, 1e-10))

    # DCT for MFCCs
    mfcc = np.zeros((n_frames, n_mfcc), dtype=np.float32)
    for k in range(n_mfcc):
        for n in range(n_mels):
            mfcc[:, k] += mel_spec[:, n] * np.cos(np.pi * k * (2 * n + 1) / (2 * n_mels))
    mfcc *= np.sqrt(2.0 / n_mels)

    return mfcc


def compute_mel_spectrogram(audio, sr, n_fft=1024, hop=256, n_mels=80):
    """Compute log mel spectrogram."""
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
    pad = n_fft // 2
    audio = np.pad(audio, (pad, pad), mode='reflect')
    n_frames = max(1, (len(audio) - n_fft) // hop)
    window = np.hanning(n_fft).astype(np.float32)

    mag = np.zeros((n_frames, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_frames):
        s = i * hop
        frame = audio[s:s + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        fft = np.fft.rfft(frame * window)
        mag[i] = np.abs(fft) ** 2

    mel_fb = _mel_filterbank(sr, n_fft, n_mels, 0, min(sr // 2, 8000))
    mel_spec = np.dot(mag, mel_fb.T)
    return np.log(np.maximum(mel_spec, 1e-10))


def _mel_filterbank(sr, n_fft, n_mels, fmin, fmax):
    """Create mel filterbank matrix."""
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_lo = hz2mel(fmin)
    mel_hi = hz2mel(fmax)
    mel_pts = np.linspace(mel_lo, mel_hi, n_mels + 2)
    hz_pts = mel2hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = bins[m], bins[m + 1], bins[m + 2]
        for k in range(left, center):
            if center > left:
                fb[m, k] = (k - left) / (center - left)
        for k in range(center, right):
            if right > center:
                fb[m, k] = (right - k) / (right - center)
    return fb


def compute_spectral_envelope(audio, sr, n_fft=1024, n_bands=32):
    """Compute average spectral envelope in n_bands frequency bands."""
    n_frames = max(1, len(audio) // (n_fft // 2))
    window = np.hanning(n_fft).astype(np.float32)
    avg_spec = np.zeros(n_fft // 2 + 1, dtype=np.float32)

    count = 0
    for i in range(n_frames):
        s = i * (n_fft // 2)
        frame = audio[s:s + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        fft = np.fft.rfft(frame * window)
        avg_spec += np.abs(fft)
        count += 1

    if count > 0:
        avg_spec /= count

    # Reduce to n_bands
    spec_len = len(avg_spec)
    band_size = spec_len // n_bands
    envelope = np.zeros(n_bands, dtype=np.float32)
    for b in range(n_bands):
        s = b * band_size
        e = min(s + band_size, spec_len)
        envelope[b] = np.mean(avg_spec[s:e])

    return envelope


def detect_gender(f0_values):
    """Detect gender from F0 statistics. Returns 'male' or 'female'."""
    if len(f0_values) == 0:
        return "male"  # default
    median_f0 = np.median(f0_values)
    # Male: 75-180 Hz, Female: 165-300 Hz, boundary ~170 Hz
    return "female" if median_f0 > 170 else "male"


def select_base_model(language, gender, available_models, project_root):
    """Select the best base model for the language and gender."""
    # Check what models are actually available
    models_dir = os.path.join(project_root, "models", "voices")
    available = set()
    if os.path.isdir(models_dir):
        for f in os.listdir(models_dir):
            if f.endswith('.onnx'):
                available.add(f.replace('.onnx', ''))

    # Try exact language match
    if language in BASE_MODEL_MAP:
        model = BASE_MODEL_MAP[language].get(gender, BASE_MODEL_MAP[language].get("male"))
        if model in available:
            return model

    # Try language prefix
    lang_prefix = language.split('_')[0].split('-')[0]
    if lang_prefix in BASE_MODEL_MAP:
        model = BASE_MODEL_MAP[lang_prefix].get(gender, BASE_MODEL_MAP[lang_prefix].get("male"))
        if model in available:
            return model

    # Fallback: pick best available Indian model for gender
    gender_fallbacks = {
        "male": ["hi_IN-pratham-medium", "hi_IN-rohan-medium", "te_IN-venkatesh-medium", "en_US-ryan-medium"],
        "female": ["hi_IN-priyamvada-medium", "te_IN-maya-medium", "en_US-lessac-medium", "ne_NP-google-medium"],
    }
    for model in gender_fallbacks.get(gender, gender_fallbacks["male"]):
        if model in available:
            return model

    # Ultimate fallback
    if available:
        return sorted(available)[0]
    return "en_US-lessac-medium"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--sample_rate', type=int, default=22050)
    parser.add_argument('--base_model', default="auto")
    parser.add_argument('--project_root', default=".")
    parser.add_argument('--language', default="auto")
    args = parser.parse_args()

    print_progress(0, "Preparing voice analysis dataset")

    wavs_dir = os.path.join(args.dataset_dir, "wavs")
    if not os.path.isdir(wavs_dir):
        print("ERROR: wavs directory not found: {}".format(wavs_dir), file=sys.stderr)
        sys.exit(1)

    wav_files = sorted([f for f in os.listdir(wavs_dir) if f.endswith('.wav')])
    if not wav_files:
        print("ERROR: No WAV files found", file=sys.stderr)
        sys.exit(1)

    print("Found {} WAV segments".format(len(wav_files)))
    print_progress(5, "Loading segments")

    # ---- Load all segments and compute features ----
    all_f0 = []
    all_mfcc = []
    all_mel = []
    all_envelope = []
    all_energy = []
    all_durations = []
    total_duration = 0.0

    for i, wf in enumerate(wav_files):
        pct = 10 + (i / len(wav_files)) * 60
        print_progress(pct, "Analyzing segment {}/{}".format(i + 1, len(wav_files)))

        audio, sr = load_wav(os.path.join(wavs_dir, wf))
        if len(audio) < sr:  # skip < 1s
            continue

        seg_dur = len(audio) / sr
        total_duration += seg_dur
        all_durations.append(seg_dur)

        # F0 estimation
        f0 = estimate_f0(audio, sr)
        if len(f0) > 0:
            all_f0.extend(f0.tolist())

        # MFCCs
        mfcc = compute_mfcc(audio, sr, n_mfcc=13)
        all_mfcc.append(np.mean(mfcc, axis=0))

        # Mel spectrogram
        mel = compute_mel_spectrogram(audio, sr)
        all_mel.append(np.mean(mel, axis=0))

        # Spectral envelope
        env = compute_spectral_envelope(audio, sr, n_bands=32)
        all_envelope.append(env)

        # RMS energy
        rms = np.sqrt(np.mean(audio ** 2))
        all_energy.append(float(rms))

    if not all_mfcc:
        print("ERROR: No valid audio segments for analysis", file=sys.stderr)
        sys.exit(1)

    print_progress(75, "Computing voice profile")

    # ---- Aggregate voice characteristics ----
    f0_array = np.array(all_f0, dtype=np.float32)
    gender = detect_gender(f0_array)

    voice_features = {
        "f0_mean": float(np.mean(f0_array)) if len(f0_array) > 0 else 120.0,
        "f0_std": float(np.std(f0_array)) if len(f0_array) > 0 else 20.0,
        "f0_min": float(np.percentile(f0_array, 5)) if len(f0_array) > 0 else 80.0,
        "f0_max": float(np.percentile(f0_array, 95)) if len(f0_array) > 0 else 200.0,
        "f0_median": float(np.median(f0_array)) if len(f0_array) > 0 else 120.0,
        "gender": gender,
        "mean_energy": float(np.mean(all_energy)),
        "energy_range": float(np.max(all_energy) - np.min(all_energy)) if len(all_energy) > 1 else 0.0,
        "mean_mfcc": np.mean(all_mfcc, axis=0).tolist(),
        "std_mfcc": np.std(all_mfcc, axis=0).tolist() if len(all_mfcc) > 1 else [0.0] * 13,
        "mean_mel": np.mean(all_mel, axis=0).tolist(),
        "mean_spectral_envelope": np.mean(all_envelope, axis=0).tolist(),
        "speaking_rate_seg_per_sec": len(wav_files) / max(total_duration, 1.0),
        "total_duration": round(total_duration, 2),
        "num_segments": len(wav_files),
        "num_voiced_frames": len(f0_array),
    }

    # ---- Select base model ----
    language = args.language if args.language != "auto" else "hi"  # Default to Hindi for Indian context
    base_model = args.base_model
    if base_model == "auto" or base_model == "en_US-lessac-medium":
        # Auto-select based on detected gender and language
        base_model = select_base_model(language, gender, [], args.project_root)
        print("Auto-selected base model: {} (gender={}, lang={})".format(base_model, gender, language))

    print_progress(85, "Writing dataset files")

    # ---- Save voice features ----
    features_path = os.path.join(args.output_dir, "voice_features.json")
    with open(features_path, 'w', encoding='utf-8') as f:
        json.dump(voice_features, f, indent=2, ensure_ascii=False)

    # Save numpy arrays for training
    np.savez(
        os.path.join(args.output_dir, "voice_features.npz"),
        f0_values=f0_array,
        mean_mfcc=np.array(voice_features["mean_mfcc"], dtype=np.float32),
        std_mfcc=np.array(voice_features["std_mfcc"], dtype=np.float32),
        mean_mel=np.array(voice_features["mean_mel"], dtype=np.float32),
        spectral_envelope=np.array(voice_features["mean_spectral_envelope"], dtype=np.float32),
    )

    # Dataset summary
    summary = {
        "num_segments": len(wav_files),
        "total_duration_sec": round(total_duration, 2),
        "sample_rate": args.sample_rate,
        "base_model": base_model,
        "detected_gender": gender,
        "detected_language": language,
        "f0_mean": voice_features["f0_mean"],
        "f0_range": "{:.0f}-{:.0f}Hz".format(voice_features["f0_min"], voice_features["f0_max"]),
    }
    with open(os.path.join(args.output_dir, "dataset_summary.json"), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Write config
    config = {
        "audio": {"sample_rate": args.sample_rate, "n_mels": 80, "hop_length": 256, "n_fft": 1024},
        "model": {"type": "voice_adaptation", "base_model": base_model},
        "voice": voice_features,
    }
    with open(os.path.join(args.output_dir, "config.json"), 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print_progress(100, "Dataset ready: {} segments, {:.1f}s, gender={}, base={}".format(
        len(wav_files), total_duration, gender, base_model))
    print("Voice features: {}".format(features_path))
    print("Gender: {}, F0: {:.0f}Hz ({:.0f}-{:.0f})".format(
        gender, voice_features["f0_mean"], voice_features["f0_min"], voice_features["f0_max"]))
    print("Base model: {}".format(base_model))


if __name__ == "__main__":
    main()
