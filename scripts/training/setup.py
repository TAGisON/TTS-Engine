#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS-Engine Training Environment Setup

Checks and installs required Python packages for voice adaptation training.
All dependencies are lightweight (numpy, scipy, soundfile) -- no PyTorch needed.

Usage:
  python setup.py
"""
from __future__ import print_function
import importlib
import subprocess
import sys

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


REQUIRED_PACKAGES = [
    ("numpy", "numpy>=1.22.0"),
    ("scipy", "scipy>=1.9.0"),
    ("soundfile", "soundfile>=0.12.0"),
    ("pydub", "pydub>=0.25.0"),
]

# Optional but recommended
OPTIONAL_PACKAGES = [
    ("webrtcvad", "webrtcvad>=2.0.10"),
]


def check_package(name):
    """Check if a package is importable."""
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, '__version__', 'unknown')
        return True, version
    except ImportError:
        return False, None


def install_package(pip_spec):
    """Install a package via pip."""
    try:
        subprocess.check_call(
            [sys.executable, '-m', 'pip', 'install', pip_spec, '--quiet'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except subprocess.CalledProcessError:
        return False


def main():
    print("TTS-Engine Training Setup")
    print("=" * 50)
    print("Python: {} ({})".format(sys.version.split()[0], sys.executable))
    print("Platform: {}".format(sys.platform))
    print("")

    all_ok = True

    print("Required packages:")
    for name, pip_spec in REQUIRED_PACKAGES:
        found, version = check_package(name)
        if found:
            print("  [OK] {} ({})".format(name, version))
        else:
            print("  [--] {} not found, installing...".format(name))
            if install_package(pip_spec):
                found, version = check_package(name)
                if found:
                    print("  [OK] {} ({}) installed".format(name, version))
                else:
                    print("  [FAIL] {} install failed".format(name))
                    all_ok = False
            else:
                print("  [FAIL] {} install failed".format(name))
                all_ok = False

    print("")
    print("Optional packages:")
    for name, pip_spec in OPTIONAL_PACKAGES:
        found, version = check_package(name)
        if found:
            print("  [OK] {} ({})".format(name, version))
        else:
            print("  [--] {} not found (optional)".format(name))

    # Check for ffmpeg (needed by pydub for MP3/non-WAV)
    print("")
    print("External tools:")
    import shutil
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        print("  [OK] ffmpeg found: {}".format(ffmpeg))
    else:
        print("  [--] ffmpeg not found (needed for MP3/non-WAV input)")
        print("       Install from https://ffmpeg.org or via package manager")

    espeak = shutil.which('espeak-ng')
    if not espeak:
        # Check project tools directory
        import os
        for p in ['tools/piper/espeak-ng.exe', 'tools/piper/espeak-ng']:
            if os.path.isfile(p):
                espeak = p
                break
    if espeak:
        print("  [OK] espeak-ng found: {}".format(espeak))
    else:
        print("  [--] espeak-ng not found (optional, for phonemization)")

    print("")
    if all_ok:
        print("Setup complete -- all required packages available")
        print("PROGRESS=100 Setup complete")
    else:
        print("Setup incomplete -- some packages could not be installed")
        print("PROGRESS=100 Setup incomplete")
        sys.exit(1)


if __name__ == "__main__":
    main()
