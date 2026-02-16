#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS-Engine Voice Training - Audio Preprocessor (v2)
Preprocesses reference audio for voice model training:
  1. Load audio (MP3, WAV, FLAC, OGG via pydub/soundfile)
  2. Convert to mono 22050Hz
  3. Noise reduction (spectral gating)
  4. Normalize loudness to -20dB
  5. Segment into utterance-length clips (2-15s) using silence detection
  6. Save segments as 16-bit PCM WAV + metadata.json

Usage:
  python preprocess.py --audio_path=input.mp3 --output_dir=./dataset --sample_rate=22050
"""
from __future__ import print_function
import argparse
import os
import sys
import json
import struct
import numpy as np
from pathlib import Path

# Force UTF-8 stdout on Windows to avoid charmap encoding errors
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


def print_progress(pct, msg=""):
    """Print progress in format parseable by Go pipeline."""
    print("PROGRESS={:.1f} {}".format(pct, msg), flush=True)


def load_audio(path, target_sr=22050):
    """Load audio from any format, convert to mono float32 at target sample rate."""
    ext = os.path.splitext(path)[1].lower()

    # Try pydub first (handles MP3, M4A, OGG, FLAC, WAV)
    try:
        from pydub import AudioSegment
        audio_seg = AudioSegment.from_file(path)
        audio_seg = audio_seg.set_channels(1).set_frame_rate(target_sr).set_sample_width(2)
        data = np.array(audio_seg.get_array_of_samples(), dtype=np.float32) / 32768.0
        return data, target_sr
    except Exception:
        pass

    # Try soundfile (handles WAV, FLAC, OGG)
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype='float32')
        if len(data.shape) > 1:
            data = data.mean(axis=1)
        if sr != target_sr:
            data = resample_audio(data, sr, target_sr)
        return data, target_sr
    except Exception:
        pass

    # Fallback: raw WAV parser
    if ext == '.wav':
        data, sr = load_wav_raw(path)
        if sr != target_sr:
            data = resample_audio(data, sr, target_sr)
        return data, target_sr

    raise RuntimeError("Cannot load audio: {}. Install ffmpeg for MP3.".format(path))


def load_wav_raw(path):
    """Load WAV without external dependencies."""
    with open(path, 'rb') as f:
        content = f.read()
    if content[:4] != b'RIFF' or content[8:12] != b'WAVE':
        raise ValueError("Not a valid WAV file")
    sr = struct.unpack_from('<I', content, 24)[0]
    bits = struct.unpack_from('<H', content, 34)[0]
    pos = 12
    while pos < len(content) - 8:
        chunk_id = content[pos:pos + 4]
        chunk_size = struct.unpack_from('<I', content, pos + 4)[0]
        if chunk_id == b'data':
            raw = content[pos + 8:pos + 8 + chunk_size]
            if bits == 16:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            else:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return samples, sr
        pos += 8 + chunk_size
        if pos % 2 != 0:
            pos += 1
    raise ValueError("No data chunk in WAV")


def resample_audio(data, orig_sr, target_sr):
    """Resample audio. Prefer scipy, fallback to linear interpolation."""
    if orig_sr == target_sr:
        return data
    try:
        from scipy.signal import resample as scipy_resample
        num_samples = int(len(data) * target_sr / orig_sr)
        return scipy_resample(data, num_samples).astype(np.float32)
    except ImportError:
        ratio = target_sr / orig_sr
        output_len = int(len(data) * ratio)
        indices = np.arange(output_len) / ratio
        int_idx = np.clip(indices.astype(int), 0, len(data) - 2)
        frac = indices - int_idx
        return (data[int_idx] * (1.0 - frac) + data[int_idx + 1] * frac).astype(np.float32)


def noise_reduce(audio, sr, strength=0.5):
    """Spectral-gating noise reduction."""
    frame_len = int(0.025 * sr)
    hop_len = int(0.010 * sr)
    n_frames = max(1, (len(audio) - frame_len) // hop_len + 1)

    energies = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = i * hop_len
        frame = audio[s:s + frame_len]
        if len(frame) < frame_len:
            break
        energies[i] = np.sum(frame ** 2)

    if n_frames < 3:
        return audio

    threshold_idx = max(1, int(n_frames * 0.15))
    noise_threshold = np.sort(energies)[threshold_idx] * 2.5

    output = audio.copy()
    for i in range(n_frames):
        s = i * hop_len
        e = min(s + hop_len, len(output))
        if energies[i] < noise_threshold:
            gain = max(0.02, (energies[i] / (noise_threshold + 1e-12)) ** 0.5) * (1.0 - strength)
            output[s:e] *= gain

    return output


def normalize_loudness(audio, target_db=-20):
    """Normalize RMS loudness."""
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-10:
        return audio
    target_rms = 10 ** (target_db / 20.0)
    return np.clip(audio * (target_rms / rms), -1.0, 1.0).astype(np.float32)


def trim_silence(audio, sr, threshold_db=-40, frame_ms=50):
    """Trim leading and trailing silence."""
    threshold = 10 ** (threshold_db / 20.0)
    frame_len = int(frame_ms * sr / 1000)
    start = 0
    for i in range(0, len(audio) - frame_len, frame_len):
        if np.sqrt(np.mean(audio[i:i + frame_len] ** 2)) > threshold:
            start = max(0, i - frame_len)
            break
    end = len(audio)
    for i in range(len(audio) - frame_len, frame_len, -frame_len):
        if np.sqrt(np.mean(audio[i:i + frame_len] ** 2)) > threshold:
            end = min(len(audio), i + 2 * frame_len)
            break
    if end <= start:
        return audio
    return audio[start:end]


def segment_audio(audio, sr, min_seg=2.0, max_seg=10.0):
    """Segment audio into utterance-length clips via silence detection."""
    frame_len = int(0.020 * sr)  # 20ms frames
    n_frames = len(audio) // frame_len
    if n_frames < 2:
        return [(0, len(audio))] if len(audio) / sr >= min_seg else []

    energies = np.array([
        np.sqrt(np.mean(audio[i * frame_len:(i + 1) * frame_len] ** 2))
        for i in range(n_frames)
    ])

    threshold = np.percentile(energies, 20) * 2.0
    min_silence_frames = int(0.2 * sr / frame_len)
    segments = []
    seg_start = 0
    silence_count = 0

    for i in range(n_frames):
        if energies[i] < threshold:
            silence_count += 1
        else:
            if silence_count >= min_silence_frames:
                seg_end = i - silence_count // 2
                s_sample = seg_start * frame_len
                e_sample = seg_end * frame_len
                dur = (e_sample - s_sample) / sr
                if dur >= min_seg:
                    if dur <= max_seg:
                        segments.append((s_sample, e_sample))
                    else:
                        chunk = int(max_seg * sr)
                        p = s_sample
                        while p < e_sample:
                            ce = min(p + chunk, e_sample)
                            if (ce - p) / sr >= min_seg:
                                segments.append((p, ce))
                            p = ce
                seg_start = seg_end
            silence_count = 0

    # Trailing
    s_sample = seg_start * frame_len
    e_sample = len(audio)
    dur = (e_sample - s_sample) / sr
    if dur >= min_seg:
        if dur <= max_seg:
            segments.append((s_sample, e_sample))
        else:
            chunk = int(max_seg * sr)
            p = s_sample
            while p < e_sample:
                ce = min(p + chunk, e_sample)
                if (ce - p) / sr >= min_seg:
                    segments.append((p, ce))
                p = ce

    # Fallback
    if not segments:
        chunk = int(max_seg * sr)
        for pos in range(0, len(audio), chunk):
            end = min(pos + chunk, len(audio))
            if (end - pos) / sr >= min_seg:
                segments.append((pos, end))

    return segments


def save_wav(path, audio, sr):
    """Save audio as 16-bit PCM WAV."""
    pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    raw = pcm.tobytes()
    with open(path, 'wb') as f:
        f.write(b'RIFF')
        f.write(struct.pack('<I', 36 + len(raw)))
        f.write(b'WAVE')
        f.write(b'fmt ')
        f.write(struct.pack('<IHHIIHH', 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b'data')
        f.write(struct.pack('<I', len(raw)))
        f.write(raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audio_path', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--sample_rate', type=int, default=22050)
    parser.add_argument('--min_segment', type=float, default=2.0)
    parser.add_argument('--max_segment', type=float, default=10.0)
    args = parser.parse_args()

    print_progress(0, "Starting audio preprocessing")
    os.makedirs(args.output_dir, exist_ok=True)
    wavs_dir = os.path.join(args.output_dir, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)

    # Load
    print_progress(5, "Loading audio")
    try:
        audio, sr = load_audio(args.audio_path, args.sample_rate)
    except Exception as e:
        print("ERROR: Failed to load audio: {}".format(e), file=sys.stderr)
        sys.exit(1)

    duration = len(audio) / sr
    print("Loaded: {:.1f}s at {}Hz".format(duration, sr))
    if duration < 5.0:
        print("ERROR: Audio too short ({:.1f}s). Need >= 5s.".format(duration), file=sys.stderr)
        sys.exit(1)
    print_progress(10, "Loaded {:.1f}s".format(duration))

    # Clean
    audio = audio - np.mean(audio)  # DC removal
    print_progress(15, "Trimming silence")
    audio = trim_silence(audio, sr)
    print_progress(20, "Noise reduction")
    audio = noise_reduce(audio, sr, strength=0.5)
    print_progress(30, "Normalizing loudness")
    audio = normalize_loudness(audio, target_db=-20)

    # Segment
    print_progress(40, "Segmenting")
    segments = segment_audio(audio, sr, args.min_segment, args.max_segment)
    print("Found {} segments".format(len(segments)))
    if not segments:
        print("ERROR: No valid segments.", file=sys.stderr)
        sys.exit(1)

    # Save
    entries = []
    total_usable = 0.0
    for i, (start, end) in enumerate(segments):
        pct = 45 + (i / max(len(segments), 1)) * 50
        print_progress(pct, "Saving segment {}/{}".format(i + 1, len(segments)))
        seg = normalize_loudness(audio[start:end], target_db=-20)
        fname = "segment_{:04d}.wav".format(i)
        save_wav(os.path.join(wavs_dir, fname), seg, sr)
        seg_dur = len(seg) / sr
        total_usable += seg_dur
        entries.append({"file": fname, "duration": round(seg_dur, 3), "text": ""})

    meta = {
        "source_file": os.path.basename(args.audio_path),
        "sample_rate": sr,
        "total_duration": round(duration, 2),
        "usable_duration": round(total_usable, 2),
        "num_segments": len(segments),
        "segments": entries,
    }
    with open(os.path.join(args.output_dir, "metadata.json"), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.output_dir, "metadata.csv"), 'w', encoding='utf-8') as f:
        for e in entries:
            f.write("{}|.|.\n".format(os.path.splitext(e["file"])[0]))

    print_progress(100, "Done: {} segments, {:.1f}s usable".format(len(segments), total_usable))


if __name__ == "__main__":
    main()
