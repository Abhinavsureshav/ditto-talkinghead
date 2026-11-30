"""Session and GPU engine management for real-time Ditto WebSocket streaming."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import struct
import threading
import time
from typing import Any, AsyncIterator, Callable

import cv2
import librosa
import numpy as np
import torch

from app.server.audio_buffer import (
    FRAME_SAMPLES,
    TARGET_SR,
    StreamingAudioChunker,
    resample_to_16k,
)
from app.server.streaming_sdk import FramePacket, RealtimeStreamSDK


BINARY_MAGIC = b"DV"
MSG_AV_FRAME = 1
MSG_IDLE_FRAME = 2
HEADER_STRUCT = struct.Struct(">2sBBIIII")  # 20 bytes aligned

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}


def pack_binary_frame(
    msg_type: int,
    frame_idx: int,
    media_ts_ms: int,
    jpeg_bytes: bytes,
    pcm16_bytes: bytes = b"",
) -> bytes:
    """Pack a video JPEG + aligned 16 kHz PCM16 slice into a single WS binary message."""
    header = HEADER_STRUCT.pack(
        BINARY_MAGIC,
        msg_type,
        0,
        frame_idx,
        media_ts_ms,
        len(jpeg_bytes),
        len(pcm16_bytes),
    )
    return header + jpeg_bytes + pcm16_bytes


def float32_to_pcm16_bytes(audio_f32: np.ndarray) -> bytes:
    """Clip float32 audio in [-1, 1] and encode as little-endian Int16 PCM bytes."""
    if len(audio_f32) == 0:
        return b""
    clipped = np.clip(audio_f32, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


@dataclass
class StreamConfig:
    avatar_name: str = "custom_character.jpg"
    max_size: int = 720
    sampling_timesteps: int = 6
    overlap_v2: int = 70
    jpeg_quality: int = 85


class DittoSessionManager:
    """Manages the singleton Ditto TensorRT SDK, avatar/audio assets, and turns."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.example_dir = repo_root / "example"
        self.upload_avatar_dir = repo_root / "tmp" / "uploads" / "avatars"
        self.upload_audio_dir = repo_root / "tmp" / "uploads" / "audio"
        self.upload_avatar_dir.mkdir(parents=True, exist_ok=True)
        self.upload_audio_dir.mkdir(parents=True, exist_ok=True)

        self.cfg_pkl = os.getenv(
            "DITTO_CFG_PKL",
            str(repo_root / "checkpoints" / "ditto_cfg" / "v0.4_hubert_cfg_trt_online.pkl"),
        )
        self.data_root = os.getenv(
            "DITTO_DATA_ROOT",
            str(repo_root / "checkpoints" / "ditto_trt_t4"),
        )
        self.default_avatar = os.getenv(
            "DITTO_DEFAULT_AVATAR",
            str(self.example_dir / "custom_character.jpg"),
        )

        self.sdk: RealtimeStreamSDK | None = None
        self._gpu_lock = asyncio.Lock()
        self._init_error: str | None = None
        self._idle_cache: dict[tuple[str, int, int], bytes] = {}
        self._idle_loop_cache: dict[tuple[str, int, int], bytes] = {}
        self._startup_ts = time.time()

    def initialize(self) -> None:
        """Load Ditto TensorRT engines and pre-register the default avatar."""
        t0 = time.perf_counter()
        self.sdk = RealtimeStreamSDK(self.cfg_pkl, self.data_root)
        if Path(self.default_avatar).is_file():
            default_max = int(os.getenv("DITTO_DEFAULT_MAX_SIZE", "720"))
            avatar_name = Path(self.default_avatar).name
            self.sdk.get_cached_source_info(self.default_avatar, max_size=default_max)
            self.get_idle_jpeg(avatar_name, max_size=default_max)
            try:
                self.get_idle_loop_blob(avatar_name, max_size=default_max)
            except Exception as exc:
                print(f"[DittoSessionManager] Idle loop prewarm skipped: {exc}", flush=True)
        elapsed = time.perf_counter() - t0
        print(f"[DittoSessionManager] Ready in {elapsed:.2f}s (data_root={self.data_root})", flush=True)

    def gpu_telemetry(self) -> dict[str, Any]:
        if not torch.cuda.is_available():
            return {
                "gpu_available": False,
                "gpu_name": "CPU",
                "device_count": 0,
                "vram_used_mb": 0.0,
                "vram_total_mb": 0.0,
                "gpus": [],
            }
        count = torch.cuda.device_count()
        gpus = []
        used_total = 0.0
        cap_total = 0.0
        for idx in range(count):
            free_b, total_b = torch.cuda.mem_get_info(idx)
            u_mb = (total_b - free_b) / (1024**2)
            t_mb = total_b / (1024**2)
            used_total += u_mb
            cap_total += t_mb
            gpus.append(
                {
                    "id": idx,
                    "name": torch.cuda.get_device_name(idx),
                    "vram_used_mb": round(u_mb, 1),
                    "vram_total_mb": round(t_mb, 1),
                }
            )
        base_name = gpus[0]["name"]
        label = f"{count}x {base_name}" if count > 1 else base_name
        return {
            "gpu_available": True,
            "gpu_name": label,
            "device_count": count,
            "vram_used_mb": round(used_total, 1),
            "vram_total_mb": round(cap_total, 1),
            "gpus": gpus,
        }

    def health_info(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.sdk is not None else "error",
            "sdk_ready": self.sdk is not None,
            "init_error": self._init_error,
            "uptime_s": round(time.time() - self._startup_ts, 1),
            "default_avatar": Path(self.default_avatar).name,
            "gpu_map": getattr(self.sdk, "gpu_map", None),
            **self.gpu_telemetry(),
        }

    def list_avatars(self) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        for directory, source in ((self.example_dir, "builtin"), (self.upload_avatar_dir, "uploaded")):
            if not directory.exists():
                continue
            for p in sorted(directory.iterdir()):
                if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS:
                    items.append({"name": p.name, "source": source})
        return items

    def list_audios(self) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        for directory, source in ((self.example_dir, "builtin"), (self.upload_audio_dir, "uploaded")):
            if not directory.exists():
                continue
            for p in sorted(directory.iterdir()):
                if p.is_file() and p.suffix.lower() in ALLOWED_AUDIO_EXTS:
                    items.append({"name": p.name, "source": source})
        return items

    def resolve_avatar_path(self, name: str) -> Path:
        safe_name = Path(name).name
        for directory in (self.upload_avatar_dir, self.example_dir):
            candidate = directory / safe_name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Avatar not found: {safe_name}")

    def resolve_audio_path(self, name: str) -> Path:
        safe_name = Path(name).name
        for directory in (self.upload_audio_dir, self.example_dir):
            candidate = directory / safe_name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Audio not found: {safe_name}")

    def save_uploaded_avatar(self, filename: str, content: bytes) -> Path:
        safe_name = Path(filename).name
        if Path(safe_name).suffix.lower() not in ALLOWED_IMAGE_EXTS:
            raise ValueError(f"Unsupported avatar format: {safe_name}")
        target = self.upload_avatar_dir / safe_name
        target.write_bytes(content)
        target_str = str(target)
        self._idle_cache = {k: v for k, v in self._idle_cache.items() if k[0] != target_str}
        self._idle_loop_cache = {k: v for k, v in self._idle_loop_cache.items() if k[0] != target_str}
        if self.sdk is not None:
            self.sdk.get_cached_source_info(target_str, max_size=720)
        return target

    def save_uploaded_audio(self, filename: str, content: bytes) -> Path:
        safe_name = Path(filename).name
        if Path(safe_name).suffix.lower() not in ALLOWED_AUDIO_EXTS:
            raise ValueError(f"Unsupported audio format: {safe_name}")
        target = self.upload_audio_dir / safe_name
        target.write_bytes(content)
        return target

    def get_idle_jpeg(self, avatar_name: str, max_size: int = 720, jpeg_quality: int = 85) -> bytes:
        """Return a JPEG frame matching the rendered avatar dimensions when idle."""
        avatar_path = str(self.resolve_avatar_path(avatar_name))
        key = (avatar_path, int(max_size), int(jpeg_quality))
        if key in self._idle_cache:
            return self._idle_cache[key]

        if self.sdk is not None:
            source_info, _ = self.sdk.get_cached_source_info(avatar_path, max_size=max_size)
            img_rgb = source_info["img_rgb_lst"][0]
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = cv2.imread(avatar_path)
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise RuntimeError(f"Failed to encode idle avatar JPEG: {avatar_path}")
        jpeg_bytes = buf.tobytes()
        self._idle_cache[key] = jpeg_bytes
        return jpeg_bytes

    def get_idle_loop_blob(
        self, avatar_name: str, max_size: int = 720, jpeg_quality: int = 80
    ) -> bytes:
        """Return a binary bundle [uint32 count][uint32 len_i, jpegBytes_i...] for idle blink/sway."""
        avatar_path = str(self.resolve_avatar_path(avatar_name))
        key = (avatar_path, int(max_size), int(jpeg_quality))
        if key in self._idle_loop_cache:
            return self._idle_loop_cache[key]

        if self.sdk is not None:
            frames = self.sdk.render_idle_loop_jpegs(
                avatar_path, max_size=max_size, jpeg_quality=jpeg_quality, num_frames=64
            )
        else:
            frames = [self.get_idle_jpeg(avatar_name, max_size=max_size, jpeg_quality=jpeg_quality)]

        parts = [struct.pack(">I", len(frames))]
        for frame in frames:
            parts.append(struct.pack(">I", len(frame)))
            parts.append(frame)
        blob = b"".join(parts)
        self._idle_loop_cache[key] = blob
        return blob

    async def get_idle_loop_blob_async(
        self, avatar_name: str, max_size: int = 720, jpeg_quality: int = 80
    ) -> bytes:
        """Async wrapper acquiring _gpu_lock before rendering uncached idle loop frames."""
        avatar_path = str(self.resolve_avatar_path(avatar_name))
        key = (avatar_path, int(max_size), int(jpeg_quality))
        if key in self._idle_loop_cache:
            return self._idle_loop_cache[key]
        async with self._gpu_lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None, self.get_idle_loop_blob, avatar_name, max_size, jpeg_quality
            )

    async def stream_audio_chunks(
        self,
        audio_iter: AsyncIterator[np.ndarray],
        cfg: StreamConfig,
        cancel_event: asyncio.Event,
        on_binary: Callable[[bytes], Any],
        on_telemetry: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """Run Ditto online streaming for incoming 16 kHz float32 audio chunks.

        Maintains sample-accurate alignment between each rendered 25 fps frame
        and its corresponding 640-sample (40 ms) PCM16 audio slice.
        """
        if self.sdk is None:
            raise RuntimeError("Ditto SDK is not initialized.")

        avatar_path = str(self.resolve_avatar_path(cfg.avatar_name))
        audio_ait = audio_iter.__aiter__()

        async def _next_nonempty_chunk() -> np.ndarray | None:
            while not cancel_event.is_set():
                try:
                    chunk = await audio_ait.__anext__()
                except StopAsyncIteration:
                    return None
                if len(chunk) > 0:
                    return chunk
            return None

        # Start fetching the first LLM+TTS audio chunk concurrently with GPU warmup
        first_chunk_task = asyncio.create_task(_next_nonempty_chunk())

        async with self._gpu_lock:
            sdk = self.sdk
            loop = asyncio.get_running_loop()

            # Setup + d0 warmup in worker thread so event loop stays responsive
            def _prepare_sdk() -> None:
                sdk.setup(
                    source_path=avatar_path,
                    encode_jpeg=True,
                    jpeg_quality=cfg.jpeg_quality,
                    keep_rgb=False,
                    profile=False,
                    max_size=cfg.max_size,
                    sampling_timesteps=cfg.sampling_timesteps,
                    overlap_v2=cfg.overlap_v2,
                )
                sdk.setup_Nd(N_d=-1, fade_in=-1, fade_out=-1, ctrl_info={})
                sdk.warmup_online_state()

            await loop.run_in_executor(None, _prepare_sdk)
            if cancel_event.is_set():
                first_chunk_task.cancel()
                try:
                    await first_chunk_task
                except BaseException:
                    pass
                aclose = getattr(audio_ait, "aclose", None)
                if callable(aclose):
                    try:
                        await aclose()
                    except BaseException:
                        pass
                await loop.run_in_executor(None, sdk.abort)
                return {"frames": 0, "wall_s": 0.0, "fps": 0.0, "ttff_ms": 0.0, "cancelled": True}

            pcm_buffer = bytearray()
            pcm_lock = threading.Lock()
            total_input_samples = 0
            audio_finished = threading.Event()
            frames_sent = 0
            ttff_ms: float | None = None
            turn_t0 = time.perf_counter()

            # Bridge frames from sdk.frame_queue -> asyncio queue
            out_queue: asyncio.Queue[FramePacket | None] = asyncio.Queue()

            def _frame_bridge() -> None:
                while True:
                    pkt = sdk.frame_queue.get()
                    if pkt is None:
                        loop.call_soon_threadsafe(out_queue.put_nowait, None)
                        break
                    loop.call_soon_threadsafe(out_queue.put_nowait, pkt)

            bridge_thread = threading.Thread(target=_frame_bridge, daemon=True)
            bridge_thread.start()

            # Producer: push incoming 16 kHz audio chunks into Ditto's (3,5,2) chunker
            chunker = StreamingAudioChunker((3, 5, 2))
            chunk_in_q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=128)

            def _audio_feeder() -> None:
                try:
                    while not cancel_event.is_set():
                        try:
                            window = chunk_in_q.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        if window is None:
                            break
                        sdk.run_chunk(window, (3, 5, 2))
                finally:
                    if cancel_event.is_set():
                        sdk.abort()
                    else:
                        sdk.close()

            feeder_thread = threading.Thread(target=_audio_feeder, daemon=True)
            feeder_thread.start()

            async def _push_audio_chunk(audio_f32: np.ndarray) -> None:
                nonlocal total_input_samples
                pcm_bytes = float32_to_pcm16_bytes(audio_f32)
                with pcm_lock:
                    pcm_buffer.extend(pcm_bytes)
                    total_input_samples += len(audio_f32)
                for window in chunker.push(audio_f32):
                    if cancel_event.is_set():
                        break
                    await loop.run_in_executor(None, chunk_in_q.put, window)

            async def _feed_async() -> None:
                try:
                    first_chunk = await first_chunk_task
                    if first_chunk is not None and not cancel_event.is_set():
                        await _push_audio_chunk(first_chunk)
                        while not cancel_event.is_set():
                            audio_f32 = await _next_nonempty_chunk()
                            if audio_f32 is None:
                                break
                            await _push_audio_chunk(audio_f32)
                    if not cancel_event.is_set():
                        for window in chunker.flush():
                            if cancel_event.is_set():
                                break
                            await loop.run_in_executor(None, chunk_in_q.put, window)
                finally:
                    aclose = getattr(audio_ait, "aclose", None)
                    if callable(aclose):
                        try:
                            await aclose()
                        except BaseException:
                            pass
                    audio_finished.set()
                    await loop.run_in_executor(None, chunk_in_q.put, None)

            feed_task = asyncio.create_task(_feed_async())

            slice_bytes = FRAME_SAMPLES * 2  # 640 int16 samples = 1280 bytes (40 ms)
            skip_warmup_frames = int(getattr(sdk.audio2motion, "fuse_length", 0)) if sdk.online_mode else 0
            recent_ts: deque[float] = deque(maxlen=30)

            try:
                while True:
                    if cancel_event.is_set():
                        break
                    pkt = await out_queue.get()
                    if pkt is None:
                        break

                    # Discard silent warmup frames emitted before speech frame 0
                    if pkt.frame_idx < skip_warmup_frames:
                        continue
                    aligned_idx = pkt.frame_idx - skip_warmup_frames

                    # Discard trailing overlap frames emitted by sdk.close() after audio ends
                    if audio_finished.is_set():
                        expected_frames = int(np.ceil(total_input_samples / FRAME_SAMPLES))
                        if aligned_idx >= expected_frames:
                            continue

                    with pcm_lock:
                        start_b = aligned_idx * slice_bytes
                        end_b = start_b + slice_bytes
                        if end_b <= len(pcm_buffer):
                            audio_slice = bytes(pcm_buffer[start_b:end_b])
                        elif start_b < len(pcm_buffer):
                            rem = bytes(pcm_buffer[start_b:])
                            audio_slice = rem + b"\x00" * (slice_bytes - len(rem))
                        else:
                            audio_slice = b"\x00" * slice_bytes

                    now = time.perf_counter()
                    if ttff_ms is None:
                        ttff_ms = (now - turn_t0) * 1000.0
                    recent_ts.append(now)
                    inst_fps = (
                        (len(recent_ts) - 1) / (recent_ts[-1] - recent_ts[0])
                        if len(recent_ts) >= 2 and recent_ts[-1] > recent_ts[0]
                        else 0.0
                    )

                    payload = pack_binary_frame(
                        MSG_AV_FRAME,
                        aligned_idx,
                        int(aligned_idx * 40),
                        pkt.jpeg or b"",
                        audio_slice,
                    )
                    await on_binary(payload)
                    frames_sent += 1

                    if on_telemetry and (frames_sent == 1 or frames_sent % 10 == 0):
                        await on_telemetry(
                            {
                                "type": "telemetry",
                                "fps": round(inst_fps, 1),
                                "ttff_ms": round(ttff_ms, 1),
                                "frames_sent": frames_sent,
                                **self.gpu_telemetry(),
                            }
                        )
            finally:
                await feed_task
                await loop.run_in_executor(None, feeder_thread.join, 5.0)
                await loop.run_in_executor(None, bridge_thread.join, 5.0)

            wall_s = time.perf_counter() - turn_t0
            avg_fps = frames_sent / wall_s if wall_s > 0 else 0.0
            return {
                "frames": frames_sent,
                "wall_s": round(wall_s, 2),
                "fps": round(avg_fps, 2),
                "ttff_ms": round(ttff_ms or 0.0, 1),
                "cancelled": cancel_event.is_set(),
            }

    async def stream_audio_file(
        self,
        audio_name: str,
        cfg: StreamConfig,
        cancel_event: asyncio.Event,
        on_binary: Callable[[bytes], Any],
        on_telemetry: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """Load an audio file, resample to 16 kHz, and stream it in 200 ms chunks."""
        audio_path = str(self.resolve_audio_path(audio_name))
        audio_raw, sr = librosa.core.load(audio_path, sr=None)
        audio_16k = resample_to_16k(audio_raw, sr)

        async def _iter_file() -> AsyncIterator[np.ndarray]:
            step = 3200  # 200 ms
            for i in range(0, len(audio_16k), step):
                if cancel_event.is_set():
                    break
                yield audio_16k[i : i + step]
                await asyncio.sleep(0)

        return await self.stream_audio_chunks(_iter_file(), cfg, cancel_event, on_binary, on_telemetry)
