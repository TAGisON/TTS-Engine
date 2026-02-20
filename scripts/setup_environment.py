#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS-Engine Python Environment Setup.

Automatically creates an isolated virtual environment and installs all
required Python dependencies for TTS-Engine's multilingual backends:
  - AI4Bharat Indic-TTS inference (Coqui TTS)
  - Meta MMS-TTS inference (HuggingFace transformers)
  - Transliteration (IndicXlit, Aksharamukha)
  - Training pipeline (piper-phonemize, ONNX export)
  - Quality evaluation (PESQ, STOI)

Usage:
    python setup_environment.py                         # Full setup
    python setup_environment.py --components inference   # Inference only
    python setup_environment.py --components training    # Training deps only
    python setup_environment.py --venv-dir ./my_venv     # Custom venv path
    python setup_environment.py --check                  # Check what's installed

Exit codes:
    0 — success
    1 — Python version too old
    2 — venv creation failed
    3 — package installation failed
"""
from __future__ import print_function

import argparse
import json
import os
import platform
import subprocess
import sys
import time


# ============================================================================
# Minimum versions
# ============================================================================

MIN_PYTHON = (3, 8)
RECOMMENDED_PYTHON = (3, 10)

# ============================================================================
# Package groups
# ============================================================================

# Core packages needed for all inference
CORE_PACKAGES = [
    "numpy>=1.24.0",
    "soundfile>=0.12.0",
    "scipy>=1.11.0",
    "onnxruntime>=1.16.0",
]

# AI4Bharat / Coqui TTS inference
INDIC_PACKAGES = [
    "TTS>=0.22.0",           # Coqui TTS for AI4Bharat models
]

# MMS-TTS / HuggingFace inference
MMS_PACKAGES = [
    "transformers>=4.35.0",
    "torch>=2.0.0",          # CPU-only recommended
]

# Transliteration
TRANSLIT_PACKAGES = [
    "aksharamukha>=2.0.0",
    "ai4bharat-transliteration>=1.1.0",
]

# Training pipeline
TRAINING_PACKAGES = [
    "piper-phonemize>=1.1.0",
    "pesq>=0.0.4",
    "pystoi>=0.3.3",
    "librosa>=0.10.0",
    "matplotlib>=3.7.0",
    "tensorboard>=2.14.0",
]

# ONNX export
ONNX_EXPORT_PACKAGES = [
    "onnx>=1.14.0",
    "onnxruntime>=1.16.0",
]

# All packages grouped by component
COMPONENT_PACKAGES = {
    "core":       CORE_PACKAGES,
    "indic":      INDIC_PACKAGES,
    "mms":        MMS_PACKAGES,
    "translit":   TRANSLIT_PACKAGES,
    "training":   TRAINING_PACKAGES,
    "onnx":       ONNX_EXPORT_PACKAGES,
}

# Predefined component sets
COMPONENT_SETS = {
    "inference": ["core", "translit"],               # Minimal inference (ONNX models)
    "full-inference": ["core", "indic", "mms", "translit"],  # Full PyTorch inference
    "training": ["core", "training", "onnx"],        # Training pipeline
    "all": list(COMPONENT_PACKAGES.keys()),          # Everything
}


# ============================================================================
# Setup functions
# ============================================================================

def check_python_version():
    """Verify Python version meets minimum requirement."""
    ver = sys.version_info[:2]
    if ver < MIN_PYTHON:
        print(f"ERROR: Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ required, "
              f"found {ver[0]}.{ver[1]}", file=sys.stderr)
        return False
    if ver < RECOMMENDED_PYTHON:
        print(f"WARNING: Python {RECOMMENDED_PYTHON[0]}.{RECOMMENDED_PYTHON[1]}+ recommended "
              f"for best compatibility (found {ver[0]}.{ver[1]})")
    return True


def create_venv(venv_dir):
    """Create a virtual environment."""
    import venv

    if os.path.isdir(venv_dir):
        print(f"Virtual environment already exists: {venv_dir}")
        return True

    print(f"Creating virtual environment: {venv_dir}")
    try:
        venv.create(venv_dir, with_pip=True, clear=False)
        print(f"Virtual environment created successfully")
        return True
    except Exception as e:
        print(f"ERROR: Failed to create venv: {e}", file=sys.stderr)
        return False


def get_venv_python(venv_dir):
    """Get the Python executable path inside the venv."""
    if platform.system() == "Windows":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def get_venv_pip(venv_dir):
    """Get the pip executable path inside the venv."""
    if platform.system() == "Windows":
        return os.path.join(venv_dir, "Scripts", "pip.exe")
    return os.path.join(venv_dir, "bin", "pip")


def upgrade_pip(venv_dir):
    """Upgrade pip in the venv."""
    pip_path = get_venv_pip(venv_dir)
    python_path = get_venv_python(venv_dir)

    print("Upgrading pip...")
    result = subprocess.run(
        [python_path, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"WARNING: pip upgrade failed: {result.stderr}", file=sys.stderr)


def install_packages(venv_dir, packages, group_name="packages"):
    """Install a list of packages into the venv."""
    if not packages:
        return True

    pip_path = get_venv_pip(venv_dir)

    print(f"\nInstalling {group_name} ({len(packages)} packages)...")
    for pkg in packages:
        print(f"  - {pkg}")

    result = subprocess.run(
        [pip_path, "install"] + packages,
        capture_output=True, text=True,
        timeout=600  # 10 minute timeout per group
    )

    if result.returncode != 0:
        print(f"WARNING: Some packages in {group_name} failed to install:", file=sys.stderr)
        print(result.stderr[-500:] if len(result.stderr) > 500 else result.stderr, file=sys.stderr)
        # Try installing one by one
        success = 0
        for pkg in packages:
            r = subprocess.run([pip_path, "install", pkg],
                             capture_output=True, text=True, timeout=300)
            if r.returncode == 0:
                success += 1
            else:
                print(f"  FAILED: {pkg}", file=sys.stderr)
        print(f"  Installed {success}/{len(packages)} packages from {group_name}")
        return success > 0

    print(f"  ✓ {group_name} installed successfully")
    return True


def install_torch_cpu(venv_dir):
    """Install PyTorch CPU-only version (much smaller than CUDA version)."""
    pip_path = get_venv_pip(venv_dir)

    print("\nInstalling PyTorch (CPU-only)...")
    result = subprocess.run(
        [pip_path, "install", "torch", "torchaudio",
         "--index-url", "https://download.pytorch.org/whl/cpu"],
        capture_output=True, text=True, timeout=600
    )

    if result.returncode != 0:
        print("WARNING: CPU-only PyTorch install failed, trying default...", file=sys.stderr)
        result = subprocess.run(
            [pip_path, "install", "torch", "torchaudio"],
            capture_output=True, text=True, timeout=600
        )

    if result.returncode == 0:
        print("  ✓ PyTorch installed successfully")
    else:
        print(f"  WARNING: PyTorch installation may have issues", file=sys.stderr)

    return result.returncode == 0


def check_installed(venv_dir):
    """Check which packages are installed in the venv."""
    python_path = get_venv_python(venv_dir)

    if not os.path.isfile(python_path):
        print(f"Virtual environment not found: {venv_dir}")
        return {}

    result = subprocess.run(
        [python_path, "-m", "pip", "list", "--format=json"],
        capture_output=True, text=True
    )

    installed = {}
    if result.returncode == 0:
        try:
            packages = json.loads(result.stdout)
            installed = {p["name"].lower(): p["version"] for p in packages}
        except json.JSONDecodeError:
            pass

    return installed


def print_status(venv_dir):
    """Print a status report of the environment."""
    installed = check_installed(venv_dir)

    if not installed:
        print("\nNo virtual environment found or empty.")
        return

    print(f"\n{'='*60}")
    print(f"TTS-Engine Python Environment Status")
    print(f"{'='*60}")
    print(f"  Venv: {os.path.abspath(venv_dir)}")
    print(f"  Python: {get_venv_python(venv_dir)}")
    print(f"  Installed packages: {len(installed)}")

    # Check each component
    component_checks = {
        "Core (numpy, scipy, onnxruntime)": ["numpy", "scipy", "onnxruntime"],
        "Indic TTS (Coqui TTS)": ["tts"],
        "MMS-TTS (transformers, torch)": ["transformers", "torch"],
        "Transliteration (aksharamukha)": ["aksharamukha"],
        "IndicXlit (ai4bharat)": ["ai4bharat-transliteration"],
        "Training (piper-phonemize)": ["piper-phonemize"],
        "Quality (PESQ, STOI)": ["pesq", "pystoi"],
        "ONNX Export": ["onnx"],
    }

    print(f"\n  Component Status:")
    for name, pkgs in component_checks.items():
        found = all(p.lower().replace("-", "_") in installed or
                    p.lower() in installed for p in pkgs)
        versions = []
        for p in pkgs:
            key = p.lower().replace("-", "_")
            v = installed.get(key, installed.get(p.lower(), "missing"))
            versions.append(f"{p}={v}")
        status = "✓" if found else "✗"
        print(f"    {status} {name}: {', '.join(versions)}")

    print(f"{'='*60}")


def write_requirements(venv_dir, components):
    """Write activated requirements to a file for reproducibility."""
    req_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements_installed.txt")
    packages = []
    for comp in components:
        if comp in COMPONENT_PACKAGES:
            packages.extend(COMPONENT_PACKAGES[comp])

    with open(req_path, "w") as f:
        f.write(f"# TTS-Engine requirements - generated {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Components: {', '.join(components)}\n")
        f.write(f"# Venv: {os.path.abspath(venv_dir)}\n\n")
        for pkg in sorted(set(packages)):
            f.write(f"{pkg}\n")

    print(f"\nRequirements written to: {req_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Setup Python environment for TTS-Engine multilingual support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Component sets:
  inference       Core + transliteration (ONNX models only, smallest)
  full-inference  Core + Coqui TTS + MMS-TTS + transliteration (PyTorch)
  training        Core + training deps + ONNX export
  all             Everything

Individual components:
  core, indic, mms, translit, training, onnx
        """
    )
    parser.add_argument("--venv-dir", default=None,
                        help="Virtual environment directory (default: ./tools/training_venv)")
    parser.add_argument("--components", nargs="+", default=["all"],
                        help="Component sets or individual components to install")
    parser.add_argument("--check", action="store_true",
                        help="Only check current installation status")
    parser.add_argument("--no-venv", action="store_true",
                        help="Install into current Python environment (not recommended)")
    parser.add_argument("--cpu-only", action="store_true", default=True,
                        help="Install CPU-only PyTorch (default, saves ~2GB)")

    args = parser.parse_args()

    # Check Python version
    if not check_python_version():
        sys.exit(1)

    # Resolve venv directory
    venv_dir = args.venv_dir
    if not venv_dir:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        venv_dir = os.path.join(project_root, "tools", "training_venv")

    # Check-only mode
    if args.check:
        print_status(venv_dir)
        sys.exit(0)

    print(f"{'='*60}")
    print(f"TTS-Engine Environment Setup")
    print(f"{'='*60}")
    print(f"  Python: {sys.version}")
    print(f"  Platform: {platform.system()} {platform.machine()}")
    print(f"  Venv: {os.path.abspath(venv_dir)}")
    print(f"  Components: {', '.join(args.components)}")
    print(f"  CPU-only: {args.cpu_only}")
    print()

    # Resolve component list
    resolved_components = set()
    for comp in args.components:
        if comp in COMPONENT_SETS:
            resolved_components.update(COMPONENT_SETS[comp])
        elif comp in COMPONENT_PACKAGES:
            resolved_components.add(comp)
        else:
            print(f"WARNING: Unknown component '{comp}', skipping", file=sys.stderr)

    if not resolved_components:
        print("ERROR: No valid components specified", file=sys.stderr)
        sys.exit(1)

    print(f"Resolved components: {sorted(resolved_components)}")

    # Create venv
    if not args.no_venv:
        if not create_venv(venv_dir):
            sys.exit(2)
        upgrade_pip(venv_dir)
    else:
        venv_dir = os.path.dirname(sys.executable)
        print("WARNING: Installing into current environment (--no-venv)")

    # Install PyTorch CPU first if needed (special index URL)
    needs_torch = "mms" in resolved_components or "indic" in resolved_components or "training" in resolved_components
    if needs_torch and args.cpu_only:
        install_torch_cpu(venv_dir)

    # Install component packages
    success = True
    for comp in sorted(resolved_components):
        packages = COMPONENT_PACKAGES.get(comp, [])
        # Filter out torch if we already installed CPU version
        if needs_torch and args.cpu_only:
            packages = [p for p in packages if not p.startswith("torch")]
        if not install_packages(venv_dir, packages, group_name=comp):
            success = False

    # Write requirements
    write_requirements(venv_dir, sorted(resolved_components))

    # Print final status
    print_status(venv_dir)

    if success:
        print(f"\n✓ Setup complete! Python path: {get_venv_python(venv_dir)}")
        print(f"\nTo activate manually:")
        if platform.system() == "Windows":
            print(f"  {os.path.join(venv_dir, 'Scripts', 'activate')}")
        else:
            print(f"  source {os.path.join(venv_dir, 'bin', 'activate')}")
    else:
        print(f"\n⚠ Setup completed with some warnings. Check output above.")
        sys.exit(3)


if __name__ == "__main__":
    main()
