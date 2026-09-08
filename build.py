# -*- coding: utf-8 -*-
"""Build a single calibration-kit executable with PyInstaller.

Usage:
    python build.py              # build to dist/calibrate.exe
    python build.py --onedir     # build to dist/calibration-kit/ (faster)
"""
import os
import subprocess
import sys


def main():
    onedir = "--onedir" in sys.argv
    cmd = [sys.executable, "-m", "PyInstaller", "calibrate.py"]
    if onedir:
        cmd += ["--onedir", "--name", "calibration-kit"]
    else:
        cmd += ["--onefile", "--name", "calibrate"]
    cmd += [
        "--collect-all", "llama_cpp",
        "--collect-all", "aiohttp",
        "--collect-all", "jinja2",
        "--hidden-import", "calibration_proxy",
    ]
    # Exclude packages present in the build environment but not used by the kit
    # itself (torch, transformers, pandas, scipy, sklearn, matplotlib, etc.).
    for mod in [
        "torch", "torchvision", "torchaudio",
        "transformers", "datasets", "tokenizers",
        "pandas", "scipy", "sklearn", "matplotlib",
        "pyarrow", "bitsandbytes", "onnxruntime",
        "tensorboard", "pytest", "pycparser",
        "psutil", "rich", "pygments",
        "authlib", "bcrypt",
    ]:
        cmd += ["--exclude-module", mod]
    subprocess.run(cmd, check=True)
    print("Build complete. Output in dist/")


if __name__ == "__main__":
    main()
