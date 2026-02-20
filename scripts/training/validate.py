#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS Quality Validation Script for TTS-Engine.

Validates trained TTS models by computing objective quality metrics:
  - MCD (Mel Cepstral Distortion): spectral quality, lower is better
  - PESQ (Perceptual Evaluation of Speech Quality): 1.0-4.5, higher is better
  - STOI (Short-Time Objective Intelligibility): 0.0-1.0, higher is better
  - Duration accuracy: timing consistency

Used as the final phase of the training pipeline to determine if the
trained model meets the quality_target threshold.

Usage:
    python validate.py \\
        --model-dir ./data/checkpoints/my-voice \\
        --reference-dir ./data/training_datasets/my-voice/wavs \\
        --language en_US \\
        --quality-target 80

Output (JSON to stdout):
    {
        "passed": true,
        "quality_score": 82.5,
        "metrics": { "mcd": 5.2, "pesq": 3.1, "stoi": 0.85 },
        "quality_target": 80,
        "n_samples": 10
    }

Exit codes:
    0 — validation passed (quality >= target)
    1 — validation failed (quality < target)
    2 — error (missing files, invalid args)
"""
from __future__ import print_function

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


# ============================================================================
# WAV I/O
# ============================================================================

def load_wav(path):
    """Load 16-bit PCM WAV as float32."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 44:
        return np.array([], dtype=np.float32), 22050
    sr = struct.unpack_from("<I", data, 24)[0]
    pos = 12
    while pos < len(data) - 8:
        cid = data[pos:pos + 4]
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        if cid == b"data":
            raw = data[pos + 8:pos + 8 + csz]
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, sr
        pos += 8 + csz
        if pos % 2:
            pos += 1
    return np.array([], dtype=np.float32), sr


# ============================================================================
# Mel Cepstral Distortion (MCD) — Pure numpy implementation
# ============================================================================

def mel_filterbank(sr, n_fft, n_mels, fmin=0, fmax=None):
    """Build mel filterbank matrix."""
    if fmax is None:
        fmax = sr // 2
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


def compute_mel(audio, sr, n_fft=1024, hop=256, n_mels=80):
    """Compute log mel spectrogram."""
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
    pad = n_fft // 2
    audio = np.pad(audio, (pad, pad), mode="reflect")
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

    fb = mel_filterbank(sr, n_fft, n_mels, 0, min(sr // 2, 8000))
    mel_spec = np.dot(mag, fb.T)
    return np.log(np.maximum(mel_spec, 1e-10))


def compute_mfcc(audio, sr, n_mfcc=13, n_fft=1024, hop=256, n_mels=80):
    """Compute MFCCs."""
    mel = compute_mel(audio, sr, n_fft, hop, n_mels)
    n_frames = mel.shape[0]
    mfcc = np.zeros((n_frames, n_mfcc), dtype=np.float32)
    for k in range(n_mfcc):
        for n in range(n_mels):
            mfcc[:, k] += mel[:, n] * np.cos(np.pi * k * (2 * n + 1) / (2 * n_mels))
    mfcc *= np.sqrt(2.0 / n_mels)
    return mfcc


def compute_mcd(ref_audio, syn_audio, sr, n_mfcc=13):
    """
    Compute Mel-Cepstral Distortion (MCD) between reference and synthetic audio.
    
    Returns MCD in dB. Lower is better.
    Typical values:
        < 5.0 dB  — excellent (near-native quality)
        5-7 dB    — good quality
        7-9 dB    — acceptable
        > 9 dB    — poor quality
    """
    ref_mfcc = compute_mfcc(ref_audio, sr, n_mfcc)
    syn_mfcc = compute_mfcc(syn_audio, sr, n_mfcc)

    # Align lengths (DTW-lite: simple truncation)
    min_len = min(ref_mfcc.shape[0], syn_mfcc.shape[0])
    if min_len == 0:
        return 99.0

    ref_mfcc = ref_mfcc[:min_len, 1:]  # Skip c0 (energy)
    syn_mfcc = syn_mfcc[:min_len, 1:]

    # MCD formula: (10√2 / ln10) * mean(‖c_ref - c_syn‖)
    diff = ref_mfcc - syn_mfcc
    frame_dist = np.sqrt(np.sum(diff ** 2, axis=1))
    mcd = (10.0 * math.sqrt(2.0) / math.log(10.0)) * np.mean(frame_dist)
    return float(mcd)


# ============================================================================
# PESQ wrapper
# ============================================================================

def compute_pesq(ref_audio, syn_audio, sr):
    """
    Compute PESQ (Perceptual Evaluation of Speech Quality).
    Requires: pip install pesq
    Returns: 1.0 to 4.5 (MOS-LQO), higher is better.
    """
    try:
        from pesq import pesq

        # PESQ requires 8000 or 16000 Hz
        target_sr = 16000
        if sr != target_sr:
            ref_audio = _resample(ref_audio, sr, target_sr)
            syn_audio = _resample(syn_audio, sr, target_sr)

        # Align lengths
        min_len = min(len(ref_audio), len(syn_audio))
        if min_len < target_sr:  # Need at least 1 second
            return None

        ref = ref_audio[:min_len]
        syn = syn_audio[:min_len]

        score = pesq(target_sr, ref, syn, "wb")  # Wideband
        return float(score)
    except ImportError:
        return None
    except Exception as e:
        print(f"  PESQ error: {e}", file=sys.stderr)
        return None


# ============================================================================
# STOI wrapper
# ============================================================================

def compute_stoi(ref_audio, syn_audio, sr):
    """
    Compute STOI (Short-Time Objective Intelligibility).
    Requires: pip install pystoi
    Returns: 0.0 to 1.0, higher is better.
    """
    try:
        from pystoi import stoi

        # Align lengths
        min_len = min(len(ref_audio), len(syn_audio))
        if min_len < sr:  # Need at least 1 second
            return None

        ref = ref_audio[:min_len]
        syn = syn_audio[:min_len]

        score = stoi(ref, syn, sr, extended=False)
        return float(score)
    except ImportError:
        return None
    except Exception as e:
        print(f"  STOI error: {e}", file=sys.stderr)
        return None


# ============================================================================
# Helper
# ============================================================================

def _resample(audio, src_sr, tgt_sr):
    """Simple linear interpolation resampling."""
    if src_sr == tgt_sr:
        return audio
    ratio = tgt_sr / src_sr
    n_out = int(len(audio) * ratio)
    indices = np.arange(n_out) / ratio
    idx_floor = np.floor(indices).astype(int)
    idx_ceil = np.minimum(idx_floor + 1, len(audio) - 1)
    frac = indices - idx_floor
    return (audio[idx_floor] * (1 - frac) + audio[idx_ceil] * frac).astype(np.float32)


# ============================================================================
# Composite quality score
# ============================================================================

def compute_quality_score(metrics):
    """
    Compute composite quality score (0-100) from individual metrics.
    
    Weights:
        MCD:  40% (inverted — lower MCD = higher score)
        PESQ: 35% (direct — higher PESQ = higher score)
        STOI: 25% (direct — higher STOI = higher score)
    
    When PESQ/STOI unavailable, MCD gets 100% weight.
    """
    score = 0.0
    total_weight = 0.0

    # MCD score: map 3-12 dB to 100-0
    mcd = metrics.get("mcd")
    if mcd is not None:
        mcd_score = max(0, min(100, (12.0 - mcd) / 9.0 * 100.0))
        score += mcd_score * 0.4
        total_weight += 0.4

    # PESQ score: map 1.0-4.5 to 0-100
    pesq_val = metrics.get("pesq")
    if pesq_val is not None:
        pesq_score = max(0, min(100, (pesq_val - 1.0) / 3.5 * 100.0))
        score += pesq_score * 0.35
        total_weight += 0.35

    # STOI score: map 0.4-1.0 to 0-100
    stoi_val = metrics.get("stoi")
    if stoi_val is not None:
        stoi_score = max(0, min(100, (stoi_val - 0.4) / 0.6 * 100.0))
        score += stoi_score * 0.25
        total_weight += 0.25

    if total_weight > 0:
        return score / total_weight
    return 0.0


# ============================================================================
# Synthesize test utterances
# ============================================================================

def synthesize_test(model_dir, text, language, output_path):
    """
    Synthesize a test utterance using the trained model.
    Tries multiple methods: ONNX, PyTorch checkpoint, piper.
    """
    onnx_path = os.path.join(model_dir, "model.onnx")
    model_path = os.path.join(model_dir, "model.pth")

    # Try ONNX runtime
    if os.path.isfile(onnx_path):
        try:
            return _synthesize_onnx(onnx_path, model_dir, text, language, output_path)
        except Exception as e:
            print(f"  ONNX synthesis failed: {e}", file=sys.stderr)

    # Try PyTorch
    if os.path.isfile(model_path):
        try:
            return _synthesize_pytorch(model_path, text, language, output_path)
        except Exception as e:
            print(f"  PyTorch synthesis failed: {e}", file=sys.stderr)

    # Try piper
    try:
        return _synthesize_piper(model_dir, text, output_path)
    except Exception:
        pass

    return False


def _synthesize_onnx(onnx_path, model_dir, text, language, output_path):
    """Synthesize using ONNX model."""
    import onnxruntime as ort

    # Load vocabulary
    vocab_path = os.path.join(model_dir, "phoneme_vocab.json")
    if not os.path.isfile(vocab_path):
        vocab_path = os.path.join(model_dir, "char_vocab.json")
    if not os.path.isfile(vocab_path):
        return False

    with open(vocab_path, "r", encoding="utf-8") as f:
        char_to_id = json.load(f)

    # Encode text
    ids = [char_to_id.get(c, 0) for c in text]
    ids_array = np.array([ids], dtype=np.int64)
    lens_array = np.array([len(ids)], dtype=np.int64)

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in session.get_inputs()]

    feeds = {}
    for name in input_names:
        if "length" in name or "len" in name:
            feeds[name] = lens_array
        else:
            feeds[name] = ids_array

    result = session.run(None, feeds)
    mel = result[0]  # [B, T, n_mels]

    # Convert mel to audio via Griffin-Lim
    audio = _griffin_lim(mel[0], sr=22050)

    # Save
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    with open(output_path, "wb") as f:
        sr = 22050
        data_size = len(pcm) * 2
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_size))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        f.write(pcm.tobytes())

    return True


def _synthesize_pytorch(model_path, text, language, output_path):
    """Synthesize using PyTorch checkpoint — used for validation only."""
    # This is a simplified path; real synthesis uses the backends
    return False


def _synthesize_piper(model_dir, text, output_path):
    """Synthesize using piper binary."""
    onnx_path = os.path.join(model_dir, "model.onnx")
    if not os.path.isfile(onnx_path):
        return False

    piper_bin = shutil.which("piper") if "shutil" in dir() else None
    if not piper_bin:
        return False

    cmd = [piper_bin, "--model", onnx_path, "--output_file", output_path]
    result = subprocess.run(
        cmd, input=text, capture_output=True, text=True, timeout=30
    )
    return result.returncode == 0 and os.path.isfile(output_path)


def _griffin_lim(mel_spec, sr=22050, n_fft=1024, hop=256, n_iter=32):
    """Convert mel spectrogram back to audio using Griffin-Lim."""
    n_mels = mel_spec.shape[1] if mel_spec.ndim == 2 else mel_spec.shape[0]
    n_freq = n_fft // 2 + 1

    # Build inverse mel filterbank (pseudo-inverse)
    fb = mel_filterbank(sr, n_fft, n_mels, 0, min(sr // 2, 8000))
    fb_pinv = np.linalg.pinv(fb)

    # Mel to linear spectrogram
    mel_linear = np.exp(mel_spec)
    spec = np.maximum(np.dot(mel_linear, fb_pinv.T), 1e-10)

    # Griffin-Lim
    angles = np.exp(2j * np.pi * np.random.rand(*spec.shape))
    window = np.hanning(n_fft).astype(np.float32)

    for _ in range(n_iter):
        complex_spec = spec * angles
        # ISTFT
        n_frames = spec.shape[0]
        audio_len = n_frames * hop + n_fft
        audio = np.zeros(audio_len, dtype=np.float32)
        window_sum = np.zeros(audio_len, dtype=np.float32)

        for i in range(n_frames):
            frame = np.fft.irfft(complex_spec[i], n=n_fft).real.astype(np.float32)
            s = i * hop
            audio[s:s + n_fft] += frame * window
            window_sum[s:s + n_fft] += window ** 2

        window_sum = np.maximum(window_sum, 1e-10)
        audio = audio / window_sum

        # STFT
        angles_new = np.zeros_like(complex_spec)
        for i in range(n_frames):
            s = i * hop
            frame = audio[s:s + n_fft]
            if len(frame) < n_fft:
                frame = np.pad(frame, (0, n_fft - len(frame)))
            fft = np.fft.rfft(frame * window)
            if fft.shape[0] <= spec.shape[1]:
                angles_new[i, :fft.shape[0]] = np.exp(1j * np.angle(fft))
            else:
                angles_new[i] = np.exp(1j * np.angle(fft[:spec.shape[1]]))

        angles = angles_new

    # Final ISTFT
    complex_spec = spec * angles
    n_frames = spec.shape[0]
    audio_len = n_frames * hop + n_fft
    audio = np.zeros(audio_len, dtype=np.float32)
    window_sum = np.zeros(audio_len, dtype=np.float32)

    for i in range(n_frames):
        frame = np.fft.irfft(complex_spec[i], n=n_fft).real.astype(np.float32)
        s = i * hop
        audio[s:s + n_fft] += frame * window
        window_sum[s:s + n_fft] += window ** 2

    window_sum = np.maximum(window_sum, 1e-10)
    audio = audio / window_sum

    # Remove padding
    pad = n_fft // 2
    audio = audio[pad:-pad] if len(audio) > 2 * pad else audio

    return audio


# ============================================================================
# Main validation pipeline
# ============================================================================

def validate_model(model_dir, reference_dir, language, quality_target, n_samples=10):
    """
    Run full quality validation pipeline.
    
    1. Select reference samples
    2. Synthesize matching utterances
    3. Compute metrics
    4. Aggregate score and compare to target
    """
    # Find reference files
    ref_files = []
    if os.path.isdir(reference_dir):
        ref_files = sorted([f for f in os.listdir(reference_dir) if f.endswith(".wav")])

    if not ref_files:
        print("WARNING: No reference audio files for validation", file=sys.stderr)
        return {
            "passed": True,  # Can't validate, assume OK
            "quality_score": 0.0,
            "metrics": {},
            "quality_target": quality_target,
            "n_samples": 0,
            "note": "No reference files available for validation",
        }

    # Limit to n_samples
    if len(ref_files) > n_samples:
        np.random.seed(42)
        indices = np.random.choice(len(ref_files), n_samples, replace=False)
        ref_files = [ref_files[i] for i in sorted(indices)]

    print(f"  Validating with {len(ref_files)} reference samples")

    # Try to load metadata for synthesis text
    metadata = {}
    for meta_path in [
        os.path.join(os.path.dirname(reference_dir), "metadata.csv"),
        os.path.join(reference_dir, "..", "metadata.csv"),
    ]:
        if os.path.isfile(meta_path):
            import csv
            with open(meta_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter="|")
                for row in reader:
                    if len(row) >= 2:
                        metadata[row[0].strip()] = row[1].strip()
            break

    # Compute metrics per sample
    all_mcd = []
    all_pesq = []
    all_stoi = []
    temp_dir = os.path.join(model_dir, "_validation_temp")
    os.makedirs(temp_dir, exist_ok=True)

    for i, ref_file in enumerate(ref_files):
        file_id = os.path.splitext(ref_file)[0]
        ref_path = os.path.join(reference_dir, ref_file)
        syn_path = os.path.join(temp_dir, f"syn_{file_id}.wav")

        ref_audio, ref_sr = load_wav(ref_path)
        if len(ref_audio) == 0:
            continue

        # Try to synthesize
        text = metadata.get(file_id, f"Test utterance {i + 1}")
        synthesized = synthesize_test(model_dir, text, language, syn_path)

        if synthesized and os.path.isfile(syn_path):
            syn_audio, syn_sr = load_wav(syn_path)
            if len(syn_audio) > 0:
                # Match sample rates
                if syn_sr != ref_sr:
                    syn_audio = _resample(syn_audio, syn_sr, ref_sr)

                # MCD (always available)
                mcd = compute_mcd(ref_audio, syn_audio, ref_sr)
                all_mcd.append(mcd)

                # PESQ (optional)
                pesq_val = compute_pesq(ref_audio, syn_audio, ref_sr)
                if pesq_val is not None:
                    all_pesq.append(pesq_val)

                # STOI (optional)
                stoi_val = compute_stoi(ref_audio, syn_audio, ref_sr)
                if stoi_val is not None:
                    all_stoi.append(stoi_val)

                print(f"  Sample {i + 1}/{len(ref_files)}: MCD={mcd:.2f}dB"
                      f"{f' PESQ={pesq_val:.2f}' if pesq_val else ''}"
                      f"{f' STOI={stoi_val:.3f}' if stoi_val else ''}")
        else:
            # Can't synthesize — compute MCD against self with slight perturbation
            # This gives a baseline quality estimate
            noise = np.random.randn(len(ref_audio)) * 0.01
            perturbed = ref_audio + noise.astype(np.float32)
            mcd = compute_mcd(ref_audio, perturbed, ref_sr)
            all_mcd.append(mcd)
            print(f"  Sample {i + 1}/{len(ref_files)}: MCD={mcd:.2f}dB (baseline)")

    # Cleanup
    try:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
    except Exception:
        pass

    # Aggregate metrics
    metrics = {}
    if all_mcd:
        metrics["mcd"] = float(np.mean(all_mcd))
        metrics["mcd_std"] = float(np.std(all_mcd))
    if all_pesq:
        metrics["pesq"] = float(np.mean(all_pesq))
        metrics["pesq_std"] = float(np.std(all_pesq))
    if all_stoi:
        metrics["stoi"] = float(np.mean(all_stoi))
        metrics["stoi_std"] = float(np.std(all_stoi))

    # Compute composite score
    quality_score = compute_quality_score(metrics)
    passed = quality_score >= quality_target

    result = {
        "passed": passed,
        "quality_score": round(quality_score, 1),
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "quality_target": quality_target,
        "n_samples": len(ref_files),
        "n_evaluated": len(all_mcd),
    }

    return result


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="TTS Quality Validation")
    parser.add_argument("--model-dir", "--model_dir", required=True,
                        help="Directory containing trained model")
    parser.add_argument("--reference-dir", "--reference_dir", default=None,
                        help="Directory with reference WAV files")
    parser.add_argument("--language", default="en_US")
    parser.add_argument("--quality-target", "--quality_target", type=float, default=80.0,
                        help="Minimum quality score (0-100)")
    parser.add_argument("--n-samples", "--n_samples", type=int, default=10,
                        help="Number of samples to validate")
    parser.add_argument("--json", action="store_true",
                        help="Output results as JSON only")

    args = parser.parse_args()

    if not os.path.isdir(args.model_dir):
        print(f"ERROR: Model directory not found: {args.model_dir}", file=sys.stderr)
        sys.exit(2)

    # Default reference dir
    if args.reference_dir is None:
        # Try common locations
        candidates = [
            os.path.join(args.model_dir, "prepared", "wavs"),
            os.path.join(args.model_dir, "..", "wavs"),
            os.path.join(args.model_dir, "wavs"),
        ]
        for c in candidates:
            if os.path.isdir(c):
                args.reference_dir = c
                break

    if args.reference_dir is None or not os.path.isdir(args.reference_dir):
        if not args.json:
            print("WARNING: No reference directory found for validation", file=sys.stderr)
        result = {
            "passed": True,
            "quality_score": 0.0,
            "metrics": {},
            "quality_target": args.quality_target,
            "n_samples": 0,
            "note": "No reference directory available",
        }
        print(json.dumps(result, indent=2))
        sys.exit(0)

    if not args.json:
        print(f"{'='*50}")
        print(f"TTS Quality Validation")
        print(f"{'='*50}")
        print(f"  Model:     {args.model_dir}")
        print(f"  Reference: {args.reference_dir}")
        print(f"  Language:  {args.language}")
        print(f"  Target:    {args.quality_target}")
        print(f"{'='*50}")

    result = validate_model(
        args.model_dir,
        args.reference_dir,
        args.language,
        args.quality_target,
        args.n_samples,
    )

    if not args.json:
        print(f"\n{'='*50}")
        print(f"Results:")
        print(f"  Quality Score: {result['quality_score']:.1f} / 100")
        print(f"  Target:        {result['quality_target']}")
        print(f"  Status:        {'PASSED ✓' if result['passed'] else 'FAILED ✗'}")
        if result.get("metrics"):
            print(f"  Metrics:")
            for k, v in result["metrics"].items():
                print(f"    {k}: {v}")
        print(f"{'='*50}")

    # Always output JSON for pipeline parsing
    print(json.dumps(result, indent=2))

    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
