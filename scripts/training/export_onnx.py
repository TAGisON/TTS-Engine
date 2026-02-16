#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS-Engine Voice Profile Exporter (v2)

Exports the trained voice adaptation profile as a single portable file
that the Go engine can load at runtime to apply voice adaptation.

File format: TTS-ENGINE-VOICE-PROFILE-V2
  - 32-byte magic header
  - 4 bytes: JSON metadata length (little-endian uint32)
  - N bytes: JSON metadata (voice profile, adaptation params)
  - 4 bytes: NPZ weights length (little-endian uint32)
  - M bytes: NPZ weights (voice_model.npz contents)

Usage:
  python export_onnx.py --model_dir=./output --output_dir=./output \
    --voice_id=myvoice --base_model=hi_IN-pratham-medium
"""
from __future__ import print_function
import argparse
import json
import os
import struct
import sys
import numpy as np

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


def print_progress(pct, msg=""):
    print("PROGRESS={:.1f} {}".format(pct, msg), flush=True)


MAGIC_HEADER = b'TTS-ENGINE-VOICE-PROFILE-V2\x00\x00\x00\x00\x00'  # 32 bytes


def main():
    parser = argparse.ArgumentParser(description="Export voice adaptation profile")
    parser.add_argument('--model_dir', required=True, help="Directory with trained model")
    parser.add_argument('--output_dir', required=True, help="Output directory")
    parser.add_argument('--voice_id', default="custom_voice", help="Voice identifier")
    parser.add_argument('--base_model', default="auto", help="Base model used for training")
    parser.add_argument('--project_root', default=".", help="Project root")
    args = parser.parse_args()

    print_progress(0, "Exporting voice profile")

    # ---- Load voice profile ----
    profile_path = os.path.join(args.model_dir, "voice_profile.json")
    if not os.path.isfile(profile_path):
        print("ERROR: voice_profile.json not found in {}".format(args.model_dir), file=sys.stderr)
        sys.exit(1)

    with open(profile_path, 'r', encoding='utf-8') as f:
        profile = json.load(f)

    print("Loaded voice profile: similarity={:.1f}%".format(
        profile.get('training', {}).get('best_similarity', 0)))

    print_progress(20, "Loading model weights")

    # ---- Load model weights ----
    weights_path = os.path.join(args.model_dir, "voice_model.npz")
    if not os.path.isfile(weights_path):
        print("ERROR: voice_model.npz not found in {}".format(args.model_dir), file=sys.stderr)
        sys.exit(1)

    with open(weights_path, 'rb') as f:
        weights_data = f.read()

    print("Model weights: {:.1f} KB".format(len(weights_data) / 1024))

    print_progress(40, "Preparing export metadata")

    # ---- Build export metadata ----
    export_meta = {
        "format": "TTS-ENGINE-VOICE-PROFILE-V2",
        "version": "2.0",
        "voice_id": args.voice_id,
        "base_model": profile.get('base_model', args.base_model),
        "sample_rate": profile.get('sample_rate', 22050),
        "training": profile.get('training', {}),
        "voice_characteristics": profile.get('voice_characteristics', {}),
        "adaptation_params": profile.get('adaptation_params', {}),
    }

    meta_json = json.dumps(export_meta, indent=2, ensure_ascii=False).encode('utf-8')

    print_progress(60, "Writing voice profile file")

    # ---- Write combined file ----
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "{}.voice".format(args.voice_id))

    with open(output_path, 'wb') as f:
        # Magic header (32 bytes)
        f.write(MAGIC_HEADER)
        # JSON metadata length + data
        f.write(struct.pack('<I', len(meta_json)))
        f.write(meta_json)
        # Weights length + data
        f.write(struct.pack('<I', len(weights_data)))
        f.write(weights_data)

    file_size = os.path.getsize(output_path)
    print("Exported: {} ({:.1f} KB)".format(output_path, file_size / 1024))

    print_progress(80, "Writing companion config")

    # ---- Write companion JSON config for easy inspection ----
    config_path = os.path.join(args.output_dir, "{}.voice.json".format(args.voice_id))
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(export_meta, f, indent=2, ensure_ascii=False)

    print("Config:   {}".format(config_path))

    # ---- Copy to models/custom if available ----
    custom_dir = os.path.join(args.project_root, "models", "custom")
    if os.path.isdir(os.path.dirname(custom_dir)):
        os.makedirs(custom_dir, exist_ok=True)
        import shutil
        custom_path = os.path.join(custom_dir, "{}.voice".format(args.voice_id))
        shutil.copy2(output_path, custom_path)
        custom_config = os.path.join(custom_dir, "{}.voice.json".format(args.voice_id))
        shutil.copy2(config_path, custom_config)
        print("Copied to: {}".format(custom_dir))

    # ---- Summary ----
    sim = export_meta.get('training', {}).get('best_similarity', 0)
    f0 = export_meta.get('voice_characteristics', {}).get('f0_mean', 0)
    gender = export_meta.get('voice_characteristics', {}).get('gender', 'unknown')

    print("")
    print("=" * 50)
    print("Voice Profile Export Complete")
    print("=" * 50)
    print("  Voice ID:     {}".format(args.voice_id))
    print("  Base Model:   {}".format(export_meta.get('base_model', 'unknown')))
    print("  Similarity:   {:.1f}%".format(sim))
    print("  Gender:       {}".format(gender))
    print("  F0:           {:.0f} Hz".format(f0))
    print("  File:         {}".format(output_path))
    print("  Size:         {:.1f} KB".format(file_size / 1024))
    print("=" * 50)

    print_progress(100, "Export complete: {}".format(output_path))


if __name__ == "__main__":
    main()
