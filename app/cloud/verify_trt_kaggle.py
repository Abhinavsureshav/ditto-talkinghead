"""Phase 3 verification: load Ditto online StreamSDK on Tesla T4 and run a short test clip."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import cv2
import librosa
import numpy as np
import torch


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from stream_pipeline_online import StreamSDK

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="checkpoints/ditto_trt_t4")
    parser.add_argument("--cfg_pkl", type=str, default="checkpoints/ditto_cfg/v0.4_hubert_cfg_trt_online.pkl")
    parser.add_argument("--avatar", type=str, default="example/custom_character.jpg")
    parser.add_argument("--audio", type=str, default="example/voice-preview.wav")
    parser.add_argument("--max_seconds", type=float, default=2.0)
    parser.add_argument("--output", type=str, default="tmp/phase3_verify.mp4")
    args = parser.parse_args()

    os.makedirs(Path(args.output).parent, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    sdk = StreamSDK(args.cfg_pkl, args.data_root)
    init_s = time.perf_counter() - t0
    print(f"[Verify] StreamSDK initialized in {init_s:.2f}s")

    t1 = time.perf_counter()
    sdk.setup(args.avatar, args.output)
    setup_s = time.perf_counter() - t1
    print(f"[Verify] Avatar registered ({args.avatar}) in {setup_s:.2f}s")

    audio, _ = librosa.core.load(args.audio, sr=16000)
    max_samples = int(args.max_seconds * 16000)
    if max_samples > 0 and len(audio) > max_samples:
        audio = audio[:max_samples]

    num_f = math.ceil(len(audio) / 16000 * 25)
    sdk.setup_Nd(N_d=num_f, fade_in=-1, fade_out=-1, ctrl_info={})

    chunksize = (3, 5, 2)
    padded = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), audio], 0)
    split_len = int(sum(chunksize) * 0.04 * 16000) + 80

    t2 = time.perf_counter()
    chunks = 0
    for i in range(0, len(padded), chunksize[1] * 640):
        chunk = padded[i : i + split_len]
        if len(chunk) < split_len:
            chunk = np.pad(chunk, (0, split_len - len(chunk)), mode="constant")
        sdk.run_chunk(chunk, chunksize)
        chunks += 1
    sdk.close()
    infer_s = time.perf_counter() - t2

    cap = cv2.VideoCapture(sdk.tmp_output_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    free_b, total_b = torch.cuda.mem_get_info()
    used_vram_mb = (total_b - free_b) / (1024**2)
    peak_torch_mb = torch.cuda.max_memory_allocated() / (1024**2)
    fps = frame_count / infer_s if infer_s > 0 else 0.0
    print(
        f"[Verify] Chunks={chunks} | Frames={frame_count} ({width}x{height}) | "
        f"Infer+Write={infer_s:.2f}s ({fps:.1f} fps) | "
        f"GPU Used VRAM={used_vram_mb:.1f} MB (Torch Peak={peak_torch_mb:.1f} MB)"
    )
    if frame_count <= 0:
        raise RuntimeError("Phase 3 verification produced 0 video frames.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
