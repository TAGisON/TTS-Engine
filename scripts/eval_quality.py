#!/usr/bin/env python3
"""PESQ + STOI + SNR evaluation suite for TTS-Engine output.

Usage:
    python eval_quality.py <reference.wav> <degraded.wav>
    python eval_quality.py --snr-only <audio.wav>

Requirements:
    pip install pesq pystoi numpy soundfile scipy
"""
import sys
import argparse
import json
import numpy as np
import soundfile as sf


def resample_to(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio to target sample rate."""
    if orig_sr == target_sr:
        return audio
    from scipy.signal import resample
    num_samples = int(len(audio) * target_sr / orig_sr)
    return resample(audio, num_samples)


def evaluate_pesq(ref: np.ndarray, deg: np.ndarray, sr: int = 16000) -> float:
    """Compute PESQ score (1.0 - 4.5)."""
    from pesq import pesq
    min_len = min(len(ref), len(deg))
    return pesq(sr, ref[:min_len], deg[:min_len], 'wb')


def evaluate_stoi(ref: np.ndarray, deg: np.ndarray, sr: int = 16000) -> float:
    """Compute STOI score (0.0 - 1.0)."""
    from pystoi import stoi
    min_len = min(len(ref), len(deg))
    return stoi(ref[:min_len], deg[:min_len], sr, extended=False)


def measure_snr(audio: np.ndarray, sr: int, frame_ms: int = 25) -> dict:
    """Measure SNR using frame-based energy analysis."""
    frame_size = int(sr * frame_ms / 1000)
    energies = []
    for i in range(0, len(audio) - frame_size, frame_size):
        frame = audio[i:i + frame_size]
        energies.append(np.sum(frame ** 2) / frame_size)

    energies = np.array(energies)
    threshold = np.percentile(energies, 15)

    noise_energy = np.mean(energies[energies <= threshold]) if np.any(energies <= threshold) else 1e-10
    signal_energy = np.mean(energies[energies > threshold]) if np.any(energies > threshold) else 1e-10

    snr = 10 * np.log10(signal_energy / max(noise_energy, 1e-10))
    return {
        "snr_db": round(float(snr), 2),
        "signal_rms": round(float(np.sqrt(signal_energy)), 6),
        "noise_rms": round(float(np.sqrt(noise_energy)), 6),
    }


def quality_label(metric: str, value: float) -> str:
    """Return human-readable quality label."""
    if metric == "pesq":
        if value > 4.0: return "Excellent"
        if value > 3.5: return "Good"
        if value > 3.0: return "Fair"
        return "Poor"
    elif metric == "stoi":
        if value > 0.9: return "Excellent"
        if value > 0.75: return "Good"
        if value > 0.6: return "Fair"
        return "Poor"
    elif metric == "snr":
        if value > 30: return "Excellent"
        if value > 20: return "Good"
        if value > 10: return "Fair"
        return "Poor"
    return "Unknown"


def main():
    parser = argparse.ArgumentParser(description="TTS-Engine quality evaluation")
    parser.add_argument("reference", help="Reference WAV file (or audio file for --snr-only)")
    parser.add_argument("degraded", nargs="?", help="Degraded/synthesized WAV file")
    parser.add_argument("--snr-only", action="store_true", help="Only measure SNR")
    parser.add_argument("--sr", type=int, default=16000, help="Evaluation sample rate")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    results = {}

    if args.snr_only:
        audio, sr = sf.read(args.reference)
        audio = resample_to(audio, sr, args.sr)
        snr = measure_snr(audio, args.sr)
        results["snr"] = snr
        results["snr"]["quality"] = quality_label("snr", snr["snr_db"])
    else:
        if not args.degraded:
            print("Error: degraded file required for PESQ/STOI evaluation")
            sys.exit(1)

        ref, ref_sr = sf.read(args.reference)
        deg, deg_sr = sf.read(args.degraded)

        ref = resample_to(ref, ref_sr, args.sr)
        deg = resample_to(deg, deg_sr, args.sr)

        pesq_score = evaluate_pesq(ref, deg, args.sr)
        stoi_score = evaluate_stoi(ref, deg, args.sr)
        snr = measure_snr(deg, args.sr)

        results = {
            "pesq": {"score": round(pesq_score, 3), "quality": quality_label("pesq", pesq_score)},
            "stoi": {"score": round(stoi_score, 3), "quality": quality_label("stoi", stoi_score)},
            "snr": {**snr, "quality": quality_label("snr", snr["snr_db"])},
        }

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for metric, data in results.items():
            print(f"\n{'=' * 40}")
            print(f"  {metric.upper()}")
            print(f"{'=' * 40}")
            for k, v in data.items():
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
