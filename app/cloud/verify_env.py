"""Preflight environment verification script for remote cloud GPU instances.

Checks disk usage (against Lightning AI's 10 GB free storage limit), GPU
compute capability, CUDA/cuDNN/PyTorch/TensorRT compatibility, gcc for Cython
blending, ffmpeg, and Ditto checkpoint availability without modifying anything.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def check_disk(path: Path) -> None:
    targets = [path]
    for extra in (Path("/kaggle/working"), Path("/kaggle/input")):
        if extra.exists():
            targets.append(extra)
    for target in targets:
        usage = shutil.disk_usage(target)
        total_gb = usage.total / (1024**3)
        used_gb = usage.used / (1024**3)
        free_gb = usage.free / (1024**3)
        print(f"[Disk] {target} | Total={total_gb:.2f} GB | Used={used_gb:.2f} GB | Free={free_gb:.2f} GB")

    home = Path.home()
    try:
        out = subprocess.check_output(["du", "-sh", str(home)], text=True, stderr=subprocess.DEVNULL).strip()
        print(f"[Disk] Home usage ({home}): {out}")
    except Exception:
        pass


def check_system_tools() -> None:
    for tool in ("gcc", "g++", "ffmpeg", "git", "git-lfs", "conda", "mamba", "cloudflared", "nvidia-smi"):
        found = shutil.which(tool)
        print(f"[Tool] {tool}: {found if found else 'MISSING'}")


def check_python_packages() -> None:
    print(f"[Python] {sys.version.split()[0]} ({sys.executable})")

    try:
        import torch

        print(f"[PyTorch] {torch.__version__} | CUDA available={torch.cuda.is_available()} | torch.version.cuda={torch.version.cuda}")
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                cap = torch.cuda.get_device_capability(idx)
                vram_gb = props.total_memory / (1024**3)
                ampere_plus = cap[0] >= 8
                print(
                    f"[GPU {idx}] {props.name} | SM {cap[0]}.{cap[1]} | VRAM={vram_gb:.2f} GB | "
                    f"Ampere+ prebuilt TRT compatible={ampere_plus}"
                )
            try:
                print(f"[cuDNN] version={torch.backends.cudnn.version()} | enabled={torch.backends.cudnn.enabled}")
            except Exception as exc:
                print(f"[cuDNN] check failed: {exc}")
    except ImportError as exc:
        print(f"[PyTorch] MISSING ({exc})")

    for mod_name in ("tensorrt", "polygraphy", "cuda", "onnxruntime", "librosa", "cv2", "mediapipe", "fastapi", "uvicorn"):
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"[Pkg] {mod_name}: {ver}")
        except Exception as exc:
            print(f"[Pkg] {mod_name}: MISSING/ERROR ({exc})")


def check_checkpoints(repo_root: Path) -> None:
    ckpt_dir = repo_root / "checkpoints"
    if not ckpt_dir.exists():
        print(f"[Checkpoints] MISSING directory: {ckpt_dir}")
        return

    for sub in ("ditto_cfg", "ditto_onnx", "ditto_pytorch", "ditto_trt_Ampere_Plus", "ditto_trt_custom"):
        p = ckpt_dir / sub
        if not p.exists():
            continue
        files = [f for f in p.rglob("*") if f.is_file()]
        size_gb = sum(f.stat().st_size for f in files) / (1024**3)
        print(f"[Checkpoints] {sub}: {len(files)} files, {size_gb:.3f} GB")

    plugin = ckpt_dir / "ditto_onnx" / "libgrid_sample_3d_plugin.so"
    print(f"[Checkpoints] libgrid_sample_3d_plugin.so: {'OK' if plugin.is_file() else 'MISSING'}")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    print(f"=== Ditto Cloud Environment Verification ({repo_root}) ===")
    check_disk(repo_root)
    check_system_tools()
    check_python_packages()
    check_checkpoints(repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
