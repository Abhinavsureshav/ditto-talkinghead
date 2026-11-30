"""Phase 4 benchmark: measure real-time streaming FPS, TTFF, VRAM, and per-stage latency."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time

import librosa
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.server.audio_buffer import StreamingAudioChunker
from app.server.streaming_sdk import FramePacket, RealtimeStreamSDK


def run_benchmark_case(
    sdk: RealtimeStreamSDK,
    avatar: str,
    audio_16k,
    max_size: int,
    sampling_timesteps: int,
    overlap_v2: int,
    jpeg_quality: int,
    warmup_d0: bool,
) -> dict:
    sdk.setup(
        source_path=avatar,
        encode_jpeg=True,
        jpeg_quality=jpeg_quality,
        keep_rgb=False,
        profile=True,
        max_size=max_size,
        sampling_timesteps=sampling_timesteps,
        overlap_v2=overlap_v2,
    )
    num_f = math.ceil(len(audio_16k) / 16000 * 25)
    sdk.setup_Nd(N_d=num_f, fade_in=-1, fade_out=-1, ctrl_info={})

    if warmup_d0:
        sdk.warmup_online_state()

    frames: list[FramePacket] = []
    first_frame_ts: list[float] = []
    start_ts = time.perf_counter()

    def _drain() -> None:
        while True:
            pkt = sdk.frame_queue.get()
            if pkt is None:
                break
            if not first_frame_ts:
                first_frame_ts.append(time.perf_counter())
            frames.append(pkt)

    consumer = threading.Thread(target=_drain, daemon=True)
    consumer.start()

    # Simulate streaming audio arrival chunk-by-chunk (200 ms hop)
    chunker = StreamingAudioChunker((3, 5, 2))
    hop_samples = 3200
    feed_t0 = time.perf_counter()
    for i in range(0, len(audio_16k), hop_samples):
        for window in chunker.push(audio_16k[i : i + hop_samples]):
            sdk.run_chunk(window, (3, 5, 2))
    for window in chunker.flush():
        sdk.run_chunk(window, (3, 5, 2))
    feed_done_s = time.perf_counter() - feed_t0

    sdk.close()
    consumer.join()
    total_s = time.perf_counter() - start_ts

    ttff_ms = ((first_frame_ts[0] - feed_t0) * 1000.0) if first_frame_ts else -1.0
    audio_s = len(audio_16k) / 16000.0
    n_frames = len(frames)
    fps = n_frames / total_s if total_s > 0 else 0.0
    rtf = total_s / audio_s if audio_s > 0 else 0.0
    avg_jpeg_kb = (
        sum(len(f.jpeg or b"") for f in frames) / max(1, n_frames) / 1024.0
    )
    res_str = f"{frames[0].width}x{frames[0].height}" if frames else "0x0"

    used_vram_mb = 0.0
    if torch.cuda.is_available():
        for dev_idx in range(torch.cuda.device_count()):
            free_b, total_b = torch.cuda.mem_get_info(dev_idx)
            used_vram_mb += (total_b - free_b) / (1024**2)

    return {
        "config": {
            "max_size": max_size,
            "resolution": res_str,
            "sampling_timesteps": sampling_timesteps,
            "overlap_v2": overlap_v2,
            "jpeg_quality": jpeg_quality,
            "warmup_d0": warmup_d0,
        },
        "resolution": res_str,
        "audio_duration_s": round(audio_s, 2),
        "frames_generated": n_frames,
        "ttff_ms": round(ttff_ms, 1),
        "feed_time_s": round(feed_done_s, 2),
        "total_wall_s": round(total_s, 2),
        "sustained_fps": round(fps, 2),
        "realtime_factor": round(rtf, 3),
        "realtime_25fps_achieved": fps >= 25.0,
        "avg_jpeg_kb": round(avg_jpeg_kb, 1),
        "gpu_vram_used_mb": round(used_vram_mb, 1),
        "stages_ms": sdk.get_stage_summary(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="checkpoints/ditto_trt_t4")
    parser.add_argument("--cfg_pkl", default="checkpoints/ditto_cfg/v0.4_hubert_cfg_trt_online.pkl")
    parser.add_argument("--avatar", default="example/custom_character.jpg")
    parser.add_argument("--audio", default="example/voice-preview.wav")
    parser.add_argument("--gpu_split", default="auto", choices=["auto", "single", "decode1", "decode_lmdm1", "warp_decode1"])
    parser.add_argument("--out_json", default="tmp/phase9_benchmark.json")
    args = parser.parse_args()

    t_init = time.perf_counter()
    sdk = RealtimeStreamSDK(args.cfg_pkl, args.data_root, gpu_split=args.gpu_split)
    init_s = time.perf_counter() - t_init

    t_reg = time.perf_counter()
    _, cache_hit = sdk.get_cached_source_info(args.avatar, max_size=1920)
    reg_cold_s = time.perf_counter() - t_reg

    audio_16k, _ = librosa.core.load(args.audio, sr=16000)

    # Short warm-up pass (2s) to compile Cython blend & warm CUDA/TRT caches
    print("Warming up CUDA/TensorRT kernels and Cython blender...", flush=True)
    _ = run_benchmark_case(
        sdk,
        args.avatar,
        audio_16k[: 2 * 16000],
        max_size=1920,
        sampling_timesteps=10,
        overlap_v2=70,
        jpeg_quality=85,
        warmup_d0=True,
    )

    cases = [
        {"max_size": 720, "sampling_timesteps": 10, "overlap_v2": 70, "jpeg_quality": 85, "warmup_d0": True},
        {"max_size": 720, "sampling_timesteps": 8, "overlap_v2": 60, "jpeg_quality": 85, "warmup_d0": True},
        {"max_size": 720, "sampling_timesteps": 6, "overlap_v2": 60, "jpeg_quality": 80, "warmup_d0": True},
        {"max_size": 1200, "sampling_timesteps": 6, "overlap_v2": 60, "jpeg_quality": 85, "warmup_d0": True},
    ]

    results = []
    for idx, cfg in enumerate(cases, start=1):
        print(f"Running Benchmark Case {idx}/{len(cases)}: {cfg} ...", flush=True)
        res = run_benchmark_case(sdk, args.avatar, audio_16k, **cfg)
        results.append(res)
        print(
            f"  -> {res['resolution']} | {res['frames_generated']} frames in {res['total_wall_s']}s | "
            f"FPS={res['sustained_fps']} | TTFF={res['ttff_ms']}ms | RTF={res['realtime_factor']} | "
            f"JPEG={res['avg_jpeg_kb']}KB | VRAM={res['gpu_vram_used_mb']}MB",
            flush=True,
        )

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_label = f"{gpu_count}x {torch.cuda.get_device_name(0)}" if gpu_count > 1 else (torch.cuda.get_device_name(0) if gpu_count == 1 else "CPU")
    report = {
        "gpu": gpu_label,
        "gpu_split": args.gpu_split,
        "gpu_map": sdk.gpu_map,
        "sdk_init_s": round(init_s, 2),
        "avatar_register_cold_s": round(reg_cold_s, 3),
        "cases": results,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print("\n=== FULL BENCHMARK REPORT ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
