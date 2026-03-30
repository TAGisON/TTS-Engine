#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Download all required TTS models for the TTS-Engine.

Downloads:
  1. MMS-TTS models (facebook/mms-tts-*) via HuggingFace transformers
     Languages: pa, ur, mr, bn, gu, ta, kn, as, or
  2. AI4Bharat Indic-TTS placeholders (auto-downloaded by Coqui TTS at runtime)

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --models-dir ./models
    python scripts/download_models.py --mms-only
    python scripts/download_models.py --indic-only
"""
import argparse
import json
import os
import sys
import time

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


# ============================================================================
# MMS-TTS Models (Meta)
# ============================================================================

MMS_MODELS = {
    "pa": "facebook/mms-tts-pan",                # Punjabi
    "ur": "facebook/mms-tts-urd-script_arabic",   # Urdu
    "mr": "facebook/mms-tts-mar",                # Marathi
    "bn": "facebook/mms-tts-ben",                # Bengali
    "gu": "facebook/mms-tts-guj",                # Gujarati
    "ta": "facebook/mms-tts-tam",                # Tamil
    "kn": "facebook/mms-tts-kan",                # Kannada
    "as": "facebook/mms-tts-asm",                # Assamese
    "or": "facebook/mms-tts-ory",                # Odia
}

# Test phrases in native scripts for validation
MMS_TEST_PHRASES = {
    "pa": "\u0a28\u0a2e\u0a38\u0a15\u0a3e\u0a30",                  # Punjabi: Namaskar
    "ur": "\u0627\u0633\u0644\u0627\u0645 \u0639\u0644\u06cc\u06a9\u0645",  # Urdu: Assalamu alaikum
    "mr": "\u0928\u092e\u0938\u094d\u0915\u093e\u0930",             # Marathi: Namaskar
    "bn": "\u09a8\u09ae\u09b8\u09cd\u0995\u09be\u09b0",             # Bengali: Namaskar
    "gu": "\u0aa8\u0aae\u0ab8\u0acd\u0a95\u0abe\u0ab0",             # Gujarati: Namaskar
    "ta": "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd",             # Tamil: Vanakkam
    "kn": "\u0ca8\u0cae\u0cb8\u0ccd\u0c95\u0cbe\u0cb0",             # Kannada: Namaskar
    "as": "\u09a8\u09ae\u09b8\u09cd\u0995\u09be\u09f0",             # Assamese: Namaskar
    "or": "\u0b28\u0b2e\u0b38\u0b4d\u0b15\u0b3e\u0b30",             # Odia: Namaskar
}

def download_mms_models(cache_dir=None):
    """Pre-download MMS-TTS models via HuggingFace transformers."""
    try:
        from transformers import VitsModel, AutoTokenizer
        import torch
    except ImportError:
        print("ERROR: transformers or torch not installed.", file=sys.stderr)
        print("Install with: pip install transformers torch", file=sys.stderr)
        return False

    success = True
    for lang, model_name in MMS_MODELS.items():
        print(f"\n{'='*60}")
        print(f"Downloading MMS model: {model_name} ({lang})")
        print(f"{'='*60}")
        start = time.time()
        try:
            load_kwargs = {}
            if cache_dir:
                load_kwargs["cache_dir"] = cache_dir

            tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
            model = VitsModel.from_pretrained(model_name, **load_kwargs)

            # Quick validation: run a tiny synthesis
            model.eval()
            test_text = MMS_TEST_PHRASES.get(lang, "hello")
            inputs = tokenizer(test_text, return_tensors="pt")
            with torch.no_grad():
                output = model(**inputs)
            sr = model.config.sampling_rate

            elapsed = time.time() - start
            print(f"  OK: {model_name} downloaded and validated")
            print(f"  Sample rate: {sr} Hz")
            print(f"  Time: {elapsed:.1f}s")

        except Exception as e:
            print(f"  FAILED: {e}", file=sys.stderr)
            success = False

    return success


# ============================================================================
# AI4Bharat / Indic-TTS Models
# ============================================================================

INDIC_LANGUAGES = {
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "ta": "Tamil",
    "kn": "Kannada",
    "as": "Assamese",
    "or": "Odia",
}

def setup_indic_models(models_dir):
    """
    Set up AI4Bharat model directories.
    
    AI4Bharat models need:
    - Coqui TTS library (pip install TTS) for PyTorch inference, OR
    - Pre-exported ONNX models (fastpitch.onnx + hifigan.onnx) for ONNX inference
    
    Since AI4Bharat models are large (~200MB each) and require specific
    Coqui TTS integration, we create the directory structure and config
    so the backend knows what's expected.
    """
    indic_dir = os.path.join(models_dir, "indic")
    os.makedirs(indic_dir, exist_ok=True)

    for lang, name in INDIC_LANGUAGES.items():
        lang_dir = os.path.join(indic_dir, lang)
        os.makedirs(lang_dir, exist_ok=True)

        # Create config.json for each language
        config_path = os.path.join(lang_dir, "config.json")
        if not os.path.exists(config_path):
            config = {
                "language": lang,
                "language_name": name,
                "backend": "ai4bharat",
                "models_needed": [
                    f"{lang_dir}/fastpitch.onnx (for ONNX inference)",
                    f"{lang_dir}/hifigan.onnx (for ONNX inference)",
                    "OR install Coqui TTS: pip install TTS"
                ],
                "audio": {
                    "sample_rate": 22050
                },
                "status": "directory_created"
            }
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)

        print(f"  AI4Bharat/{name} ({lang}): directory ready at {lang_dir}")

    # Try to check if Coqui TTS is available
    try:
        from TTS.api import TTS
        print("\n  Coqui TTS is installed - AI4Bharat models will auto-download on first use")
        return True
    except ImportError:
        print("\n  Note: Coqui TTS not installed. AI4Bharat backend will use ONNX path.")
        print("  To enable: pip install TTS")
        print("  Without Coqui TTS, you need ONNX models in models/indic/{lang}/")
        return True


# ============================================================================
# MMS Model Directory Setup (for ONNX path)
# ============================================================================

def setup_mms_dirs(models_dir):
    """Create MMS model directories."""
    mms_dir = os.path.join(models_dir, "mms")
    os.makedirs(mms_dir, exist_ok=True)

    for lang in MMS_MODELS:
        lang_dir = os.path.join(mms_dir, lang)
        os.makedirs(lang_dir, exist_ok=True)
        print(f"  MMS/{lang}: directory ready at {lang_dir}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Download TTS models")
    parser.add_argument("--models-dir", default=None,
                        help="Models directory (default: auto-detect)")
    parser.add_argument("--cache-dir", default=None,
                        help="HuggingFace cache directory for MMS models")
    parser.add_argument("--mms-only", action="store_true",
                        help="Only download MMS models")
    parser.add_argument("--indic-only", action="store_true",
                        help="Only set up AI4Bharat directories")

    args = parser.parse_args()

    # Resolve models directory
    models_dir = args.models_dir
    if not models_dir:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        models_dir = os.path.join(project_root, "models")

    print(f"Models directory: {models_dir}")
    print()

    all_ok = True

    if not args.indic_only:
        print("="*60)
        print("  STEP 1: Downloading MMS-TTS Models (Meta)")
        print("="*60)
        setup_mms_dirs(models_dir)
        if not download_mms_models(args.cache_dir):
            all_ok = False
        print()

    if not args.mms_only:
        print("="*60)
        print("  STEP 2: Setting up AI4Bharat Indic-TTS")
        print("="*60)
        setup_indic_models(models_dir)
        print()

    # Summary
    print()
    print("="*60)
    print("  SUMMARY")
    print("="*60)
    if all_ok:
        print("  All models downloaded/configured successfully!")
    else:
        print("  Some models failed to download. Check errors above.")
    print()
    mms_langs = ", ".join(sorted(MMS_MODELS.keys()))
    print(f"  MMS models ({mms_langs}): Downloaded to HuggingFace cache")
    print("    -> Will auto-load via transformers at synthesis time")
    print()
    print("  AI4Bharat models (mr, bn, gu, ta, kn, as, or):")
    print("    -> MMS fallback is now available for all these languages")
    print("    -> For higher quality: pip install TTS (Coqui)")
    print("    -> OR place ONNX models in models/indic/{lang}/")
    print()
    print("  Sanskrit (sa_IN): No MMS model available")
    print("    -> Will use Piper fallback or eSpeak")
    print()

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
