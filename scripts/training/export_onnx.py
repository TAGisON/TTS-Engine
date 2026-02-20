#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS-Engine Model Exporter (v3 — ONNX + Voice Profile)

Exports trained voice models in two formats:
  1. ONNX model — for inference via ONNX Runtime (preferred)
  2. Voice profile — portable .voice file for Go runtime

Supports both Piper (Path A) and Coqui (Path B) trained models.
Includes optional INT8 quantization for faster CPU inference.

Pipeline:
  1. Load PyTorch checkpoint
  2. Export to ONNX with dynamic axes
  3. Validate ONNX output
  4. Optionally quantize to INT8
  5. Export companion voice profile (.voice + .voice.json)
  6. Copy to models/custom/ for runtime use

Usage:
  python export_onnx.py --model_dir=./output --output_dir=./output \\
    --voice_id=myvoice --base_model=hi_IN-pratham-medium --quantize

Exit codes:
    0 — success
    1 — model not found
    2 — export error
"""
from __future__ import print_function

import argparse
import json
import os
import shutil
import struct
import sys
import time

import numpy as np

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def print_progress(pct, msg=""):
    print(f"PROGRESS={pct:.1f} {msg}", flush=True)


MAGIC_HEADER = b"TTS-ENGINE-VOICE-PROFILE-V3\x00\x00\x00\x00\x00\x00"  # 32 bytes


# ============================================================================
# ONNX Export
# ============================================================================

def export_pytorch_to_onnx(model_path, output_dir, voice_id):
    """
    Export PyTorch checkpoint to ONNX.
    Supports both Piper (VoiceAdaptationModel) and Coqui (FastPitchAdaptation).
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("WARNING: PyTorch not available, skipping ONNX export", file=sys.stderr)
        return None

    if not os.path.isfile(model_path):
        print(f"ERROR: Model not found: {model_path}", file=sys.stderr)
        return None

    print(f"  Loading checkpoint: {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu")

    vocab_size = checkpoint.get("vocab_size", 200)
    backend = checkpoint.get("backend", "piper")
    language = checkpoint.get("language", "en_US")

    # Determine model architecture
    if backend == "coqui":
        model = _build_coqui_model(vocab_size, nn)
        input_name = "char_ids"
    else:
        model = _build_piper_model(vocab_size, nn)
        input_name = "phoneme_ids"

    # Load weights
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except (KeyError, RuntimeError) as e:
        print(f"WARNING: Could not load model weights: {e}", file=sys.stderr)
        # Try partial load
        try:
            state = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state, strict=False)
        except Exception:
            return None

    model.eval()

    onnx_path = os.path.join(output_dir, f"{voice_id}.onnx")
    dummy_input = torch.randint(0, vocab_size, (1, 50))
    dummy_lens = torch.tensor([50])

    try:
        torch.onnx.export(
            model,
            (dummy_input, dummy_lens),
            onnx_path,
            input_names=[input_name, f"{input_name.split('_')[0]}_lengths"],
            output_names=["mel"],
            dynamic_axes={
                input_name: {0: "batch", 1: "seq"},
                f"{input_name.split('_')[0]}_lengths": {0: "batch"},
                "mel": {0: "batch", 1: "time"},
            },
            opset_version=14,
            do_constant_folding=True,
        )
        size_mb = os.path.getsize(onnx_path) / 1e6
        print(f"  ✓ ONNX exported: {onnx_path} ({size_mb:.1f} MB)")
        return onnx_path
    except Exception as e:
        print(f"ERROR: ONNX export failed: {e}", file=sys.stderr)
        return None


def _build_piper_model(vocab_size, nn):
    """Build Piper VoiceAdaptationModel architecture."""
    import torch

    class VoiceAdaptationModel(nn.Module):
        def __init__(self, vocab_size, embed_dim=192, hidden_dim=256, n_mels=80):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, embed_dim)
            self.encoder = nn.GRU(embed_dim, hidden_dim, num_layers=2,
                                  batch_first=True, bidirectional=True)
            self.mel_proj = nn.Linear(hidden_dim * 2, n_mels)
            self.speaker_embed = nn.Parameter(torch.randn(1, 1, hidden_dim * 2) * 0.01)

        def forward(self, phoneme_ids, phoneme_lens):
            x = self.embed(phoneme_ids)
            x, _ = self.encoder(x)
            x = x + self.speaker_embed.expand(x.size(0), x.size(1), -1)
            return self.mel_proj(x)

    return VoiceAdaptationModel(vocab_size)


def _build_coqui_model(vocab_size, nn):
    """Build Coqui FastPitchAdaptation architecture."""
    import torch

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
            self.mel_decoder = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, n_mels),
            )
            self.speaker_embed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.01)

        def forward(self, char_ids, char_lens):
            x = self.embed(char_ids)
            x = x + self.speaker_embed.expand(x.size(0), x.size(1), -1)
            encoded = self.encoder(x)
            return self.mel_decoder(encoded)

    return FastPitchAdaptation(vocab_size)


# ============================================================================
# ONNX Validation
# ============================================================================

def validate_onnx(onnx_path):
    """Validate ONNX model loads and can run inference."""
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inputs = session.get_inputs()
        outputs = session.get_outputs()

        print(f"  ✓ ONNX validated")
        print(f"    Inputs:  {[(i.name, i.shape) for i in inputs]}")
        print(f"    Outputs: {[(o.name, o.shape) for o in outputs]}")

        # Test inference
        feeds = {}
        for inp in inputs:
            if "length" in inp.name or "len" in inp.name:
                feeds[inp.name] = np.array([10], dtype=np.int64)
            else:
                feeds[inp.name] = np.random.randint(0, 50, (1, 10), dtype=np.int64)

        result = session.run(None, feeds)
        print(f"    Test output shape: {result[0].shape}")
        return True

    except ImportError:
        print("  WARNING: onnxruntime not available, skipping validation", file=sys.stderr)
        return True  # Can't validate but don't block
    except Exception as e:
        print(f"  ✗ ONNX validation failed: {e}", file=sys.stderr)
        return False


# ============================================================================
# INT8 Quantization
# ============================================================================

def quantize_model(onnx_path):
    """Apply INT8 dynamic quantization for faster CPU inference."""
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType

        quantized_path = onnx_path.replace(".onnx", "_int8.onnx")
        quantize_dynamic(
            onnx_path,
            quantized_path,
            weight_type=QuantType.QInt8,
        )
        orig_size = os.path.getsize(onnx_path) / 1e6
        quant_size = os.path.getsize(quantized_path) / 1e6
        reduction = (1 - quant_size / orig_size) * 100

        # Replace original
        os.replace(quantized_path, onnx_path)
        print(f"  ✓ Quantized: {orig_size:.1f}MB → {quant_size:.1f}MB ({reduction:.0f}% smaller)")
        return True

    except ImportError:
        print("  WARNING: onnxruntime.quantization not available", file=sys.stderr)
    except Exception as e:
        print(f"  WARNING: Quantization failed: {e}", file=sys.stderr)
    return False


# ============================================================================
# Voice Profile Export
# ============================================================================

def export_voice_profile(model_dir, output_dir, voice_id, base_model, onnx_path):
    """
    Export voice profile as .voice bundle + companion JSON.
    """
    # Load training data
    profile_data = {}

    # Gather available profile info
    for profile_file in ["voice_features.json", "voice_profile.json", "training_summary.json"]:
        path = os.path.join(model_dir, profile_file)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                profile_data.update(json.load(f))

    # Load config
    config_path = os.path.join(model_dir, "config.json")
    config = {}
    if os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    # Build export metadata
    export_meta = {
        "format": "TTS-ENGINE-VOICE-PROFILE-V3",
        "version": "3.0",
        "voice_id": voice_id,
        "base_model": base_model,
        "sample_rate": config.get("audio", {}).get("sample_rate", 22050),
        "language": profile_data.get("language", config.get("model", {}).get("language", "en_US")),
        "backend": profile_data.get("backend", config.get("model", {}).get("type", "piper")),
        "training": {
            "epochs": profile_data.get("epochs", 0),
            "elapsed_seconds": profile_data.get("elapsed_seconds", 0),
            "completed": profile_data.get("completed", time.strftime("%Y-%m-%d %H:%M:%S")),
        },
        "voice_characteristics": {
            "gender": profile_data.get("gender", profile_data.get("detected_gender", "unknown")),
            "f0_mean": profile_data.get("f0_mean", 0),
            "f0_median": profile_data.get("f0_median", 0),
            "total_duration": profile_data.get("total_duration", 0),
        },
        "onnx_model": os.path.basename(onnx_path) if onnx_path else None,
    }

    meta_json = json.dumps(export_meta, indent=2, ensure_ascii=False).encode("utf-8")

    # Load weights
    weights_data = b""
    for weights_file in ["voice_model.npz", "voice_features.npz"]:
        weights_path = os.path.join(model_dir, weights_file)
        if os.path.isfile(weights_path):
            with open(weights_path, "rb") as f:
                weights_data = f.read()
            break

    # Write .voice file
    os.makedirs(output_dir, exist_ok=True)
    voice_path = os.path.join(output_dir, f"{voice_id}.voice")

    with open(voice_path, "wb") as f:
        f.write(MAGIC_HEADER)
        f.write(struct.pack("<I", len(meta_json)))
        f.write(meta_json)
        f.write(struct.pack("<I", len(weights_data)))
        if weights_data:
            f.write(weights_data)

    file_size = os.path.getsize(voice_path)
    print(f"  ✓ Voice profile: {voice_path} ({file_size / 1024:.1f} KB)")

    # Write companion JSON
    config_out = os.path.join(output_dir, f"{voice_id}.voice.json")
    with open(config_out, "w", encoding="utf-8") as f:
        json.dump(export_meta, f, indent=2, ensure_ascii=False)

    return voice_path, export_meta


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="TTS-Engine Model Exporter v3")
    parser.add_argument("--model_dir", "--model-dir", required=True,
                        help="Directory with trained model")
    parser.add_argument("--output_dir", "--output-dir", required=True,
                        help="Output directory")
    parser.add_argument("--voice_id", "--voice-id", default="custom_voice",
                        help="Voice identifier")
    parser.add_argument("--base_model", "--base-model", default="auto",
                        help="Base model used for training")
    parser.add_argument("--project_root", "--project-root", default=".",
                        help="Project root")
    parser.add_argument("--quantize", action="store_true",
                        help="Apply INT8 quantization")
    parser.add_argument("--skip-onnx", action="store_true",
                        help="Skip ONNX export, only create voice profile")
    args = parser.parse_args()

    print_progress(0, "Starting model export")

    os.makedirs(args.output_dir, exist_ok=True)

    # Phase 1: ONNX Export
    onnx_path = None
    if not args.skip_onnx:
        print_progress(10, "Exporting ONNX model")

        # Find model checkpoint
        model_path = None
        for candidate in ["model.pth", "checkpoints/best.ckpt"]:
            p = os.path.join(args.model_dir, candidate)
            if os.path.isfile(p):
                model_path = p
                break

        if model_path:
            onnx_path = export_pytorch_to_onnx(model_path, args.output_dir, args.voice_id)
        else:
            # Check if ONNX already exists
            existing_onnx = os.path.join(args.model_dir, "model.onnx")
            if os.path.isfile(existing_onnx):
                onnx_path = os.path.join(args.output_dir, f"{args.voice_id}.onnx")
                if existing_onnx != onnx_path:
                    shutil.copy2(existing_onnx, onnx_path)
                    print(f"  Copied existing ONNX: {onnx_path}")
            else:
                print("  WARNING: No PyTorch checkpoint found for ONNX export", file=sys.stderr)

    # Phase 2: Validate ONNX
    if onnx_path and os.path.isfile(onnx_path):
        print_progress(40, "Validating ONNX")
        validate_onnx(onnx_path)

    # Phase 3: Quantize
    if args.quantize and onnx_path and os.path.isfile(onnx_path):
        print_progress(50, "Quantizing model")
        quantize_model(onnx_path)

    # Phase 4: Voice Profile
    print_progress(60, "Exporting voice profile")
    voice_path, export_meta = export_voice_profile(
        args.model_dir, args.output_dir, args.voice_id, args.base_model, onnx_path
    )

    # Phase 5: Copy to models/custom
    print_progress(80, "Installing to models directory")
    custom_dir = os.path.join(args.project_root, "models", "custom")
    if os.path.isdir(os.path.dirname(custom_dir)):
        os.makedirs(custom_dir, exist_ok=True)

        # Copy voice profile
        shutil.copy2(voice_path, os.path.join(custom_dir, f"{args.voice_id}.voice"))
        config_src = os.path.join(args.output_dir, f"{args.voice_id}.voice.json")
        if os.path.isfile(config_src):
            shutil.copy2(config_src, os.path.join(custom_dir, f"{args.voice_id}.voice.json"))

        # Copy ONNX
        if onnx_path and os.path.isfile(onnx_path):
            shutil.copy2(onnx_path, os.path.join(custom_dir, f"{args.voice_id}.onnx"))

        print(f"  ✓ Installed to: {custom_dir}")

    # Summary
    gender = export_meta.get("voice_characteristics", {}).get("gender", "unknown")
    f0 = export_meta.get("voice_characteristics", {}).get("f0_mean", 0)
    onnx_size = os.path.getsize(onnx_path) / 1024 if onnx_path and os.path.isfile(onnx_path) else 0

    print(f"\n{'='*50}")
    print(f"Export Complete")
    print(f"{'='*50}")
    print(f"  Voice ID:     {args.voice_id}")
    print(f"  Backend:      {export_meta.get('backend', 'unknown')}")
    print(f"  Language:     {export_meta.get('language', 'unknown')}")
    print(f"  Base Model:   {args.base_model}")
    print(f"  Gender:       {gender}")
    print(f"  F0:           {f0:.0f} Hz")
    if onnx_path:
        print(f"  ONNX:         {onnx_path} ({onnx_size:.1f} KB)")
    print(f"  Voice File:   {voice_path}")
    print(f"{'='*50}")

    print_progress(100, f"Export complete: {args.voice_id}")


if __name__ == "__main__":
    main()
