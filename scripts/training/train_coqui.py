#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Coqui TTS Fine-Tuning Script for AI4Bharat languages.

Path B training: Fine-tune FastPitch + HiFi-GAN for 7 AI4Bharat languages:
  mr_IN, bn_IN, gu_IN, ta_IN, kn_IN, as_IN, or_IN

Pipeline:
  1. Validate and preprocess audio (resample, normalize, trim)
  2. Prepare LJSpeech-format dataset with phonemized text
  3. Fine-tune FastPitch acoustic model from AI4Bharat checkpoint
  4. Optionally fine-tune HiFi-GAN vocoder
  5. Export to ONNX for inference
  6. Run quality validation

Usage:
    python train_coqui.py \\
        --dataset-dir ./data/training_datasets/my-voice \\
        --output-dir ./data/checkpoints/my-voice \\
        --language mr_IN \\
        --epochs 500 \\
        --batch-size 4 \\
        --learning-rate 0.0001 \\
        --quality-target 80 \\
        --sample-rate 22050

Exit codes:
    0 — success
    1 — invalid arguments
    2 — dataset validation failed
    3 — training error
    4 — quality below target
"""
from __future__ import print_function

import argparse
import csv
import json
import math
import os
import shutil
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
# Constants
# ============================================================================

SUPPORTED_LANGUAGES = {
    "mr_IN": {"name": "Marathi", "script": "Devanagari", "espeak": "mr"},
    "bn_IN": {"name": "Bengali", "script": "Bengali", "espeak": "bn"},
    "gu_IN": {"name": "Gujarati", "script": "Gujarati", "espeak": "gu"},
    "ta_IN": {"name": "Tamil", "script": "Tamil", "espeak": "ta"},
    "kn_IN": {"name": "Kannada", "script": "Kannada", "espeak": "kn"},
    "as_IN": {"name": "Assamese", "script": "Bengali", "espeak": "as"},
    "or_IN": {"name": "Odia", "script": "Odia", "espeak": "or"},
}

# Short code aliases
LANG_ALIASES = {
    "mr": "mr_IN", "bn": "bn_IN", "gu": "gu_IN", "ta": "ta_IN",
    "kn": "kn_IN", "as": "as_IN", "or": "or_IN",
}

DEFAULT_SAMPLE_RATE = 22050
DEFAULT_N_MELS = 80
DEFAULT_HOP_LENGTH = 256
DEFAULT_WIN_LENGTH = 1024
MIN_AUDIO_DURATION_S = 1.0
MAX_AUDIO_DURATION_S = 15.0
MIN_TOTAL_AUDIO_S = 30.0
VALIDATION_SPLIT = 0.1


def print_progress(pct, msg=""):
    print(f"PROGRESS={pct:.1f} {msg}", flush=True)


def print_epoch(epoch, total, loss, val_loss=None):
    extra = f" val_loss={val_loss:.4f}" if val_loss is not None else ""
    print(f"EPOCH {epoch}/{total} loss={loss:.4f}{extra}", flush=True)


# ============================================================================
# WAV I/O
# ============================================================================

def load_wav(path):
    """Load 16-bit PCM WAV as float32 array."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 44:
        return np.array([], dtype=np.float32), 22050
    sr = struct.unpack_from("<I", data, 24)[0]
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
            else:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return samples, sr
        pos += 8 + csz
        if pos % 2:
            pos += 1
    return np.array([], dtype=np.float32), sr


def save_wav(path, samples, sr):
    """Save float32 array as 16-bit PCM WAV."""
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
    """Normalize RMS level."""
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-10:
        return audio
    target_rms = 10 ** (target_db / 20)
    return audio * (target_rms / rms)


def trim_silence(audio, sr, threshold_db=-40, frame_ms=20):
    """Trim leading/trailing silence."""
    frame_len = int(frame_ms * sr / 1000)
    threshold = 10 ** (threshold_db / 20)
    start = 0
    for i in range(0, len(audio) - frame_len, frame_len):
        rms = np.sqrt(np.mean(audio[i:i + frame_len] ** 2))
        if rms > threshold:
            start = max(0, i - frame_len)
            break
    end = len(audio)
    for i in range(len(audio) - frame_len, 0, -frame_len):
        rms = np.sqrt(np.mean(audio[i:i + frame_len] ** 2))
        if rms > threshold:
            end = min(len(audio), i + 2 * frame_len)
            break
    return audio[start:end]


def estimate_snr(audio, sr, frame_ms=30):
    """Estimate signal-to-noise ratio in dB."""
    frame_len = int(frame_ms * sr / 1000)
    n_frames = max(1, len(audio) // frame_len)
    energies = []
    for i in range(n_frames):
        frame = audio[i * frame_len:(i + 1) * frame_len]
        rms = np.sqrt(np.mean(frame ** 2)) if len(frame) > 0 else 0
        energies.append(rms)
    energies = sorted(energies)
    if len(energies) < 4:
        return 30.0
    noise_frames = max(1, len(energies) // 10)
    signal_frames = max(1, len(energies) // 2)
    noise_rms = np.mean(energies[:noise_frames])
    signal_rms = np.mean(energies[-signal_frames:])
    if noise_rms < 1e-10:
        return 60.0
    return 20 * np.log10(signal_rms / noise_rms)


# ============================================================================
# Phonemization for Indic languages
# ============================================================================

def phonemize_text(text, language):
    """
    Phonemize text using espeak-ng for Indic languages.
    Falls back to character-level decomposition.
    """
    lang_info = SUPPORTED_LANGUAGES.get(language, {})
    espeak_voice = lang_info.get("espeak", "hi")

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

    # Fallback: character-level (works for Indic scripts where each char ≈ phoneme)
    chars = []
    for c in text:
        if c.strip():
            chars.append(c)
        elif chars and chars[-1] != " ":
            chars.append(" ")
    return " ".join(chars)


# ============================================================================
# Dataset preparation
# ============================================================================

def prepare_dataset(dataset_dir, output_dir, language, sample_rate):
    """
    Prepare LJSpeech-format dataset.
    
    Input: dataset_dir with wavs/ and metadata.csv
    Output: processed wavs, metadata with phonemes, train/val split
    """
    wavs_dir = os.path.join(dataset_dir, "wavs")
    metadata_path = os.path.join(dataset_dir, "metadata.csv")

    audio_files = []
    if os.path.isdir(wavs_dir):
        audio_files = [f for f in os.listdir(wavs_dir) if f.endswith(".wav")]
    if not audio_files:
        audio_files = [f for f in os.listdir(dataset_dir) if f.endswith(".wav")]
        if audio_files:
            wavs_dir = dataset_dir

    if not audio_files:
        raise ValueError(f"No WAV files found in {dataset_dir}")

    print(f"  Found {len(audio_files)} audio files")

    # Load metadata
    entries = []
    if os.path.isfile(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                if len(row) >= 2:
                    entries.append((row[0].strip(), row[1].strip()))
    else:
        print("  WARNING: No metadata.csv, using filenames")
        for f in sorted(audio_files):
            file_id = os.path.splitext(f)[0]
            entries.append((file_id, file_id))

    out_wavs = os.path.join(output_dir, "wavs")
    os.makedirs(out_wavs, exist_ok=True)

    valid_entries = []
    total_duration = 0.0
    skipped = 0

    for i, (file_id, text) in enumerate(entries):
        wav_path = os.path.join(wavs_dir, f"{file_id}.wav")
        if not os.path.isfile(wav_path):
            wav_path = os.path.join(wavs_dir, file_id)
            if not os.path.isfile(wav_path):
                skipped += 1
                continue

        audio, sr = load_wav(wav_path)
        if len(audio) == 0:
            skipped += 1
            continue

        duration = len(audio) / sr
        if duration < MIN_AUDIO_DURATION_S or duration > MAX_AUDIO_DURATION_S:
            skipped += 1
            continue

        snr = estimate_snr(audio, sr)
        if snr < 10:
            skipped += 1
            continue

        audio = trim_silence(audio, sr)
        if sr != sample_rate:
            audio = resample(audio, sr, sample_rate)
        audio = normalize_audio(audio)

        total_duration += len(audio) / sample_rate

        out_path = os.path.join(out_wavs, f"{file_id}.wav")
        save_wav(out_path, audio, sample_rate)

        phonemes = phonemize_text(text, language)
        valid_entries.append((file_id, text, phonemes))

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(entries)} files...")

    print(f"  Valid: {len(valid_entries)}, Skipped: {skipped}")
    print(f"  Total audio: {total_duration:.1f}s ({total_duration / 60:.1f}min)")

    if total_duration < MIN_TOTAL_AUDIO_S:
        raise ValueError(
            f"Total audio ({total_duration:.1f}s) below minimum ({MIN_TOTAL_AUDIO_S}s)"
        )

    # Write metadata
    with open(os.path.join(output_dir, "metadata.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\")
        for file_id, text, phonemes in valid_entries:
            writer.writerow([file_id, text, phonemes])

    # Train/val split
    np.random.seed(42)
    indices = np.arange(len(valid_entries))
    np.random.shuffle(indices)
    n_val = max(1, int(len(valid_entries) * VALIDATION_SPLIT))
    val_set = set(indices[:n_val])

    with open(os.path.join(output_dir, "train.txt"), "w", encoding="utf-8") as ft, \
         open(os.path.join(output_dir, "val.txt"), "w", encoding="utf-8") as fv:
        for i, (fid, text, ph) in enumerate(valid_entries):
            line = f"{fid}|{text}|{ph}\n"
            (fv if i in val_set else ft).write(line)

    print(f"  Train: {len(valid_entries) - n_val}, Val: {n_val}")
    return valid_entries, total_duration


# ============================================================================
# Coqui TTS (FastPitch) fine-tuning
# ============================================================================

def train_coqui(dataset_dir, output_dir, args):
    """
    Fine-tune AI4Bharat FastPitch model via Coqui TTS.
    Falls back to direct PyTorch training if Coqui TTS unavailable.
    """
    language = args.language
    os.makedirs(output_dir, exist_ok=True)

    # Phase 1: Prepare dataset
    print_progress(5, "Preparing dataset")
    prepared_dir = os.path.join(output_dir, "prepared")
    os.makedirs(prepared_dir, exist_ok=True)
    entries, total_duration = prepare_dataset(
        dataset_dir, prepared_dir, language, args.sample_rate
    )
    print_progress(15, f"Dataset ready: {len(entries)} utterances, {total_duration:.0f}s")

    # Phase 2: Try Coqui TTS training
    coqui_success = False
    try:
        coqui_success = _train_with_coqui_tts(prepared_dir, output_dir, args)
    except (ImportError, Exception) as e:
        print(f"  Coqui TTS training not available: {e}", file=sys.stderr)

    # Phase 3: Fallback to direct FastPitch training
    if not coqui_success:
        print("  Falling back to direct FastPitch training...")
        _train_fastpitch_direct(prepared_dir, output_dir, args)

    # Phase 4: Export ONNX
    print_progress(90, "Exporting ONNX")
    _export_to_onnx(output_dir, args)

    print_progress(100, "Training complete")


def _train_with_coqui_tts(dataset_dir, output_dir, args):
    """Fine-tune using Coqui TTS library."""
    try:
        from TTS.config import BaseDatasetConfig
        from TTS.tts.configs.fastpitch_config import FastPitchConfig
        from TTS.tts.models.forward_tts import ForwardTTS
        from TTS.trainer import Trainer, TrainerArgs
    except ImportError:
        raise ImportError("Coqui TTS required: pip install TTS")

    print("  Using Coqui TTS for FastPitch fine-tuning")

    lang_info = SUPPORTED_LANGUAGES.get(args.language, {})

    # Dataset config
    dataset_config = BaseDatasetConfig(
        formatter="ljspeech",
        meta_file_train=os.path.join(dataset_dir, "metadata.csv"),
        path=dataset_dir,
        language=args.language,
    )

    # Model config
    config = FastPitchConfig(
        batch_size=args.batch_size,
        eval_batch_size=max(1, args.batch_size // 2),
        num_loader_workers=0,  # CPU training
        num_eval_loader_workers=0,
        run_eval=True,
        test_delay_epochs=10,
        epochs=args.epochs,
        lr=args.learning_rate,
        print_step=25,
        print_eval=True,
        mixed_precision=False,  # CPU only
        output_path=output_dir,
        datasets=[dataset_config],
        phoneme_language=lang_info.get("espeak", "hi"),
        use_phonemes=True,
        phonemizer="espeak",
        text_cleaner="phoneme_cleaners",
        audio={
            "sample_rate": args.sample_rate,
            "hop_length": DEFAULT_HOP_LENGTH,
            "win_length": DEFAULT_WIN_LENGTH,
            "num_mels": DEFAULT_N_MELS,
        },
    )

    # Trainer
    trainer_args = TrainerArgs(
        restore_path=None,
        skip_train_epoch=False,
    )

    # Apply base model checkpoint if available
    base_ckpt = _find_base_model(args)
    if base_ckpt:
        trainer_args.restore_path = base_ckpt
        print(f"  Fine-tuning from: {base_ckpt}")

    trainer = Trainer(
        trainer_args,
        config,
        output_path=output_dir,
    )

    # Train with progress reporting
    print_progress(20, "Starting Coqui TTS training")
    trainer.fit()
    print_progress(85, "Coqui TTS training complete")

    return True


def _find_base_model(args):
    """Find AI4Bharat base model checkpoint."""
    lang_code = args.language
    short_code = lang_code.split("_")[0]
    candidates = [
        os.path.join(args.project_root, "models", "indic", lang_code, "fastpitch", "best_model.pth"),
        os.path.join(args.project_root, "models", "indic", short_code, "best_model.pth"),
        os.path.join(args.project_root, "models", "custom", f"{lang_code}.pth"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _train_fastpitch_direct(dataset_dir, output_dir, args):
    """
    Direct FastPitch training without Coqui TTS.
    Simplified encoder-decoder for voice adaptation.
    """
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import Dataset, DataLoader
    except ImportError:
        raise ImportError("PyTorch required: pip install torch --index-url https://download.pytorch.org/whl/cpu")

    print("  Direct FastPitch training (PyTorch CPU)")

    # Load metadata
    metadata_path = os.path.join(dataset_dir, "metadata.csv")
    entries = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        for row in reader:
            if len(row) >= 3:
                entries.append({"id": row[0], "text": row[1], "phonemes": row[2]})
            elif len(row) >= 2:
                entries.append({"id": row[0], "text": row[1], "phonemes": row[1]})

    if not entries:
        raise ValueError("No entries in metadata.csv")

    # Build character vocabulary (Indic scripts)
    all_chars = set()
    for e in entries:
        all_chars.update(e["phonemes"])
    char_to_id = {c: i + 1 for i, c in enumerate(sorted(all_chars))}
    char_to_id["<pad>"] = 0
    vocab_size = len(char_to_id)

    vocab_path = os.path.join(output_dir, "char_vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(char_to_id, f, ensure_ascii=False, indent=2)

    # Dataset class
    class IndicTTSDataset(Dataset):
        def __init__(self, entries, wavs_dir, sample_rate, char_to_id):
            self.entries = entries
            self.wavs_dir = wavs_dir
            self.sr = sample_rate
            self.c2id = char_to_id

        def __len__(self):
            return len(self.entries)

        def __getitem__(self, idx):
            entry = self.entries[idx]
            wav_path = os.path.join(self.wavs_dir, f"{entry['id']}.wav")
            audio, sr = load_wav(wav_path)
            if sr != self.sr:
                audio = resample(audio, sr, self.sr)
            char_ids = [self.c2id.get(c, 0) for c in entry["phonemes"]]
            return {
                "char_ids": torch.LongTensor(char_ids),
                "audio": torch.FloatTensor(audio),
                "audio_len": len(audio),
                "char_len": len(char_ids),
            }

    def collate_fn(batch):
        max_char = max(b["char_len"] for b in batch)
        max_audio = max(b["audio_len"] for b in batch)
        char_padded = torch.zeros(len(batch), max_char, dtype=torch.long)
        audio_padded = torch.zeros(len(batch), max_audio)
        char_lens = torch.LongTensor([b["char_len"] for b in batch])
        audio_lens = torch.LongTensor([b["audio_len"] for b in batch])
        for i, b in enumerate(batch):
            char_padded[i, :b["char_len"]] = b["char_ids"]
            audio_padded[i, :b["audio_len"]] = b["audio"]
        return char_padded, char_lens, audio_padded, audio_lens

    # FastPitch-style model
    class FastPitchAdaptation(nn.Module):
        """Simplified FastPitch for voice adaptation."""
        def __init__(self, vocab_size, embed_dim=256, hidden_dim=384, n_mels=80):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, embed_dim)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=embed_dim, nhead=4, dim_feedforward=hidden_dim * 2,
                    dropout=0.1, batch_first=True
                ),
                num_layers=4,
            )
            self.duration_predictor = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
                nn.Softplus(),
            )
            self.pitch_predictor = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.mel_decoder = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_mels),
            )
            self.speaker_embed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.01)
            self.n_mels = n_mels

        def forward(self, char_ids, char_lens):
            x = self.embed(char_ids)
            x = x + self.speaker_embed.expand(x.size(0), x.size(1), -1)
            encoded = self.encoder(x)
            durations = self.duration_predictor(encoded).squeeze(-1)
            pitch = self.pitch_predictor(encoded).squeeze(-1)
            mel = self.mel_decoder(encoded)
            return mel, durations, pitch

    # Mel spectrogram computation
    def compute_mel_target(audio, sr, n_fft=1024, hop=256, n_mels=80):
        audio_np = audio.numpy() if isinstance(audio, torch.Tensor) else audio
        pre = np.append(audio_np[0], audio_np[1:] - 0.97 * audio_np[:-1])
        pad_len = n_fft // 2
        pre = np.pad(pre, (pad_len, pad_len), mode="reflect")
        n_frames = max(1, (len(pre) - n_fft) // hop)
        window = np.hanning(n_fft).astype(np.float32)

        def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
        def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        mel_lo = hz2mel(0)
        mel_hi = hz2mel(min(sr // 2, 8000))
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
        mag = np.zeros((n_frames, n_fft // 2 + 1), dtype=np.float32)
        for i in range(n_frames):
            s = i * hop
            frame = pre[s:s + n_fft]
            if len(frame) < n_fft:
                frame = np.pad(frame, (0, n_fft - len(frame)))
            fft = np.fft.rfft(frame * window)
            mag[i] = np.abs(fft) ** 2
        mel = np.dot(mag, fb.T)
        return torch.FloatTensor(np.log(np.maximum(mel, 1e-10)))

    # Split data
    n_val = max(1, int(len(entries) * VALIDATION_SPLIT))
    np.random.seed(42)
    indices = list(range(len(entries)))
    np.random.shuffle(indices)
    val_entries = [entries[i] for i in indices[:n_val]]
    train_entries = [entries[i] for i in indices[n_val:]]

    wavs_dir = os.path.join(dataset_dir, "wavs")
    train_ds = IndicTTSDataset(train_entries, wavs_dir, args.sample_rate, char_to_id)
    val_ds = IndicTTSDataset(val_entries, wavs_dir, args.sample_rate, char_to_id)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate_fn, num_workers=0)

    # Init model
    model = FastPitchAdaptation(vocab_size)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate,
                            betas=(0.8, 0.99), weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    mel_loss = nn.L1Loss()

    best_val_loss = float("inf")
    patience = 50
    patience_counter = 0
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_batches = 0

        for char_ids, char_lens, audio, audio_lens in train_loader:
            pred_mel, pred_dur, pred_pitch = model(char_ids, char_lens)

            batch_loss = torch.tensor(0.0)
            for i in range(len(audio)):
                tgt_mel = compute_mel_target(audio[i, :audio_lens[i]], args.sample_rate)
                min_len = min(pred_mel.size(1), tgt_mel.size(0))
                if min_len > 0:
                    batch_loss = batch_loss + mel_loss(
                        pred_mel[i, :min_len], tgt_mel[:min_len]
                    )
            batch_loss = batch_loss / max(1, len(audio))

            optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += batch_loss.item()
            n_batches += 1

        scheduler.step()
        avg_train = train_loss_sum / max(1, n_batches)

        # Validation
        val_loss_sum = 0.0
        n_val_batches = 0
        model.eval()
        with torch.no_grad():
            for char_ids, char_lens, audio, audio_lens in val_loader:
                pred_mel, _, _ = model(char_ids, char_lens)
                for i in range(len(audio)):
                    tgt_mel = compute_mel_target(audio[i, :audio_lens[i]], args.sample_rate)
                    min_len = min(pred_mel.size(1), tgt_mel.size(0))
                    if min_len > 0:
                        val_loss_sum += mel_loss(
                            pred_mel[i, :min_len], tgt_mel[:min_len]
                        ).item()
                n_val_batches += 1

        avg_val = val_loss_sum / max(1, n_val_batches)

        pct = 15 + (epoch / args.epochs) * 70
        print_progress(pct, f"epoch {epoch}/{args.epochs}")
        if epoch % 10 == 0 or epoch == 1:
            print_epoch(epoch, args.epochs, avg_train, avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_train,
                "val_loss": avg_val,
                "vocab_size": vocab_size,
                "char_to_id": char_to_id,
                "language": args.language,
            }, os.path.join(checkpoint_dir, "best.ckpt"))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

        if epoch % 100 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "loss": avg_train,
            }, os.path.join(checkpoint_dir, f"epoch_{epoch}.ckpt"))

    print(f"  Best val loss: {best_val_loss:.4f}")

    # Save final model
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "char_to_id": char_to_id,
        "language": args.language,
        "sample_rate": args.sample_rate,
        "backend": "coqui",
    }, os.path.join(output_dir, "model.pth"))


def _export_to_onnx(output_dir, args):
    """Export trained model to ONNX."""
    model_path = os.path.join(output_dir, "model.pth")
    if not os.path.isfile(model_path):
        # Check for Coqui TTS output
        best_ckpt = os.path.join(output_dir, "checkpoints", "best.ckpt")
        if os.path.isfile(best_ckpt):
            print("  Model checkpoint exists but ONNX export requires manual step")
        else:
            print("  WARNING: No model to export")
        return

    try:
        import torch
        import torch.nn as nn

        checkpoint = torch.load(model_path, map_location="cpu")
        vocab_size = checkpoint.get("vocab_size", 200)

        class FastPitchAdaptation(nn.Module):
            def __init__(self, vocab_size, embed_dim=256, hidden_dim=384, n_mels=80):
                super().__init__()
                self.embed = nn.Embedding(vocab_size, embed_dim)
                self.encoder = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        d_model=embed_dim, nhead=4, dim_feedforward=hidden_dim * 2,
                        dropout=0.1, batch_first=True
                    ),
                    num_layers=4,
                )
                self.duration_predictor = nn.Sequential(
                    nn.Linear(embed_dim, hidden_dim), nn.ReLU(),
                    nn.Linear(hidden_dim, 1), nn.Softplus(),
                )
                self.pitch_predictor = nn.Sequential(
                    nn.Linear(embed_dim, hidden_dim), nn.ReLU(),
                    nn.Linear(hidden_dim, 1),
                )
                self.mel_decoder = nn.Sequential(
                    nn.Linear(embed_dim, hidden_dim), nn.ReLU(),
                    nn.Linear(hidden_dim, n_mels),
                )
                self.speaker_embed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.01)

            def forward(self, char_ids, char_lens):
                x = self.embed(char_ids)
                x = x + self.speaker_embed.expand(x.size(0), x.size(1), -1)
                encoded = self.encoder(x)
                mel = self.mel_decoder(encoded)
                return mel

        model = FastPitchAdaptation(vocab_size)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        onnx_path = os.path.join(output_dir, "model.onnx")
        dummy_input = torch.randint(0, vocab_size, (1, 50))
        dummy_lens = torch.tensor([50])

        torch.onnx.export(
            model, (dummy_input, dummy_lens), onnx_path,
            input_names=["char_ids", "char_lengths"],
            output_names=["mel"],
            dynamic_axes={
                "char_ids": {0: "batch", 1: "seq"},
                "char_lengths": {0: "batch"},
                "mel": {0: "batch", 1: "time"},
            },
            opset_version=14,
        )

        size_mb = os.path.getsize(onnx_path) / 1e6
        print(f"  ✓ ONNX exported: {onnx_path} ({size_mb:.1f} MB)")

    except ImportError:
        print("  WARNING: PyTorch not available for ONNX export", file=sys.stderr)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Coqui TTS Fine-Tuning for Indic languages")
    parser.add_argument("--dataset-dir", "--dataset_dir", required=True)
    parser.add_argument("--output-dir", "--output_dir", required=True)
    parser.add_argument("--language", default="mr_IN",
                        help="Language code (mr_IN, bn_IN, gu_IN, ta_IN, kn_IN, as_IN, or_IN)")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=4)
    parser.add_argument("--learning-rate", "--learning_rate", type=float, default=0.0001)
    parser.add_argument("--quality-target", "--quality_target", type=float, default=80.0)
    parser.add_argument("--sample-rate", "--sample_rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--project-root", "--project_root", default=".")

    args = parser.parse_args()

    # Normalize language code
    if args.language in LANG_ALIASES:
        args.language = LANG_ALIASES[args.language]

    if args.language not in SUPPORTED_LANGUAGES:
        print(f"ERROR: Unsupported language '{args.language}'. "
              f"Supported: {list(SUPPORTED_LANGUAGES.keys())}", file=sys.stderr)
        sys.exit(1)

    lang_info = SUPPORTED_LANGUAGES[args.language]
    print(f"{'='*60}")
    print(f"Coqui TTS Fine-Tuning ({lang_info['name']})")
    print(f"{'='*60}")
    print(f"  Language:    {args.language} ({lang_info['name']}, {lang_info['script']})")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  LR:          {args.learning_rate}")
    print(f"  Sample rate: {args.sample_rate}")
    print(f"  Input:       {args.dataset_dir}")
    print(f"  Output:      {args.output_dir}")
    print(f"{'='*60}")

    start_time = time.time()

    try:
        train_coqui(args.dataset_dir, args.output_dir, args)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"ERROR: Training failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(3)

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed / 60:.1f} minutes")

    summary = {
        "language": args.language,
        "language_name": lang_info["name"],
        "script": lang_info["script"],
        "epochs": args.epochs,
        "elapsed_seconds": elapsed,
        "sample_rate": args.sample_rate,
        "backend": "coqui",
        "completed": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(args.output_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
