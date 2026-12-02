"""Non-disk real-time wrapper around Ditto's online StreamSDK.

Preserves core Ditto models and stream_pipeline_online.py untouched while:
- Routing rendered RGB frames to an in-memory queue (with optional JPEG encoding)
- Caching AvatarRegistrar outputs per (avatar_path, max_size, crop_kwargs)
- Supporting pre-warmed online diffusion state so first-turn latency is minimized
- Collecting per-stage latency telemetry when profiling is enabled
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import os
import queue
import threading
import time
from typing import Any

import cv2
import numpy as np
import tensorrt as trt
import torch
from cuda import cudart

from core.atomic_components.audio2motion import Audio2Motion
from core.atomic_components.avatar_registrar import AvatarRegistrar, smooth_x_s_info_lst
from core.atomic_components.cfg import parse_cfg
from core.atomic_components.condition_handler import ConditionHandler
from core.atomic_components.decode_f3d import DecodeF3D
from core.atomic_components.motion_stitch import MotionStitch
from core.atomic_components.putback import PutBack
from core.atomic_components.warp_f3d import WarpF3D
from core.atomic_components.wav2feat import Wav2Feat
from core.utils.blend import blend_images_cy
from core.utils.tensorrt_utils import checkCudaErrors
from app.server.trt_optimizer import (
    CudaDeviceGuard,
    FastTRTProxy,
    ensure_cuda_device,
    try_enable_peer_access,
)
from stream_pipeline_online import StreamSDK


class _NoOpPbar:
    def update(self, n: int = 1) -> None:
        return

    def close(self) -> None:
        return


@dataclass
class FramePacket:
    frame_idx: int
    timestamp_ms: float
    rgb: np.ndarray | None = None
    jpeg: bytes | None = None
    width: int = 0
    height: int = 0


@dataclass
class StageStats:
    calls: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    samples_ms: list[float] = field(default_factory=list)

    def record(self, elapsed_ms: float) -> None:
        self.calls += 1
        self.total_ms += elapsed_ms
        if elapsed_ms > self.max_ms:
            self.max_ms = elapsed_ms
        if len(self.samples_ms) < 2000:
            self.samples_ms.append(elapsed_ms)

    def summary(self) -> dict[str, float | int]:
        if self.calls == 0:
            return {"calls": 0, "mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        arr = np.asarray(self.samples_ms, dtype=np.float64)
        return {
            "calls": self.calls,
            "mean_ms": round(self.total_ms / self.calls, 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "max_ms": round(self.max_ms, 2),
        }


class InMemoryFrameSink:
    """Replaces VideoWriterByImageIO to emit RGB or JPEG frames to a queue."""

    def __init__(
        self,
        frame_queue: queue.Queue[FramePacket | None],
        encode_jpeg: bool = True,
        jpeg_quality: int = 85,
        keep_rgb: bool = False,
        stats: dict[str, StageStats] | None = None,
    ) -> None:
        self.frame_queue = frame_queue
        self.encode_jpeg = encode_jpeg
        self.jpeg_quality = int(jpeg_quality)
        self.keep_rgb = keep_rgb
        self.stats = stats
        self.frame_idx = 0
        self.start_ts = time.perf_counter()

    def __call__(self, img_rgb: np.ndarray, fmt: str = "rgb") -> None:
        jpeg_bytes: bytes | None = None
        if self.encode_jpeg:
            t0 = time.perf_counter()
            bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR) if fmt == "rgb" else img_rgb
            ok, buf = cv2.imencode(
                ".jpg",
                bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if ok:
                jpeg_bytes = buf.tobytes()
            if self.stats is not None:
                self.stats["jpeg_encode"].record((time.perf_counter() - t0) * 1000.0)

        h, w = img_rgb.shape[:2]
        pkt = FramePacket(
            frame_idx=self.frame_idx,
            timestamp_ms=(time.perf_counter() - self.start_ts) * 1000.0,
            rgb=img_rgb.copy() if self.keep_rgb else None,
            jpeg=jpeg_bytes,
            width=w,
            height=h,
        )
        self.frame_idx += 1
        self.frame_queue.put(pkt)

    def close(self) -> None:
        self.frame_queue.put(None)


class _TimedCallable:
    def __init__(self, fn: Any, stat: StageStats) -> None:
        self._fn = fn
        self._stat = stat

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return self._fn(*args, **kwargs)
        finally:
            self._stat.record((time.perf_counter() - t0) * 1000.0)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._fn, item)


class GpuFeatureSlot:
    """Pooled GPU device allocation passing warped 3D features without host/PCIe copies."""

    __slots__ = ("_pool", "dev_ptr", "device_id", "shape", "dtype", "n_bytes", "_released")

    def __init__(
        self,
        pool: "GpuFeaturePool",
        dev_ptr: int,
        device_id: int,
        shape: tuple[int, ...],
        dtype: Any,
        n_bytes: int,
    ) -> None:
        self._pool = pool
        self.dev_ptr = int(dev_ptr)
        self.device_id = int(device_id)
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.n_bytes = int(n_bytes)
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._pool._return_ptr(self.dev_ptr, self.device_id, self.n_bytes)


class GpuFeaturePool:
    """Bounded FIFO pool of reusable CUDA device buffers on target decode GPU."""

    def __init__(self, max_slots: int = 8) -> None:
        self.max_slots = max(2, int(max_slots))
        self._cond = threading.Condition()
        self._free: list[int] = []
        self._all: list[int] = []
        self._in_use: set[int] = set()
        self._device_id: int | None = None
        self._n_bytes: int = 0
        self._closed = False

    def _free_all_locked(self) -> None:
        ptrs = list(self._all)
        dev = self._device_id
        self._free.clear()
        self._all.clear()
        self._in_use.clear()
        self._device_id = None
        self._n_bytes = 0
        if ptrs and dev is not None:
            try:
                with CudaDeviceGuard(dev):
                    for ptr in ptrs:
                        if ptr:
                            cudart.cudaFree(ptr)
            except Exception:
                pass

    def reopen(self) -> None:
        with self._cond:
            self._closed = False
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def acquire(
        self,
        device_id: int,
        shape: tuple[int, ...],
        dtype: Any,
        n_bytes: int,
    ) -> GpuFeatureSlot | None:
        device_id = int(device_id)
        n_bytes = int(n_bytes)
        with self._cond:
            if (self._device_id is not None and self._device_id != device_id) or (
                self._n_bytes > 0 and self._n_bytes != n_bytes
            ):
                if not self._in_use:
                    self._free_all_locked()

            while not self._closed:
                if self._free:
                    ptr = self._free.pop(0)
                    self._in_use.add(ptr)
                    return GpuFeatureSlot(self, ptr, device_id, shape, dtype, n_bytes)
                if len(self._all) < self.max_slots:
                    self._device_id = device_id
                    self._n_bytes = n_bytes
                    ensure_cuda_device(device_id)
                    ptr = int(checkCudaErrors(cudart.cudaMalloc(n_bytes)))
                    self._all.append(ptr)
                    self._in_use.add(ptr)
                    return GpuFeatureSlot(self, ptr, device_id, shape, dtype, n_bytes)
                self._cond.wait(timeout=0.05)
            return None

    def _return_ptr(self, ptr: int, device_id: int, n_bytes: int) -> None:
        with self._cond:
            self._in_use.discard(ptr)
            if device_id == self._device_id and n_bytes == self._n_bytes and ptr in self._all:
                if ptr not in self._free:
                    self._free.append(ptr)
            else:
                try:
                    with CudaDeviceGuard(device_id):
                        cudart.cudaFree(ptr)
                except Exception:
                    pass
            self._cond.notify_all()

    def __del__(self) -> None:
        with self._cond:
            self._free_all_locked()


class FastWarpF3D:
    """Runs WarpNetwork TRT while keeping 67 MB `f_3d` in GPU memory and caching static `f_s`."""

    def __init__(
        self,
        base_warp: WarpF3D,
        target_device_id: int,
        pool: GpuFeaturePool,
        enabled: bool = True,
    ) -> None:
        self._base = base_warp
        self._target_device_id = int(target_device_id)
        self._pool = pool
        self._enabled = bool(enabled)
        self._cached_fs_ref: np.ndarray | None = None

    def reset_cache(self) -> None:
        self._cached_fs_ref = None

    def __call__(self, f_s: np.ndarray, x_s: np.ndarray, x_d: np.ndarray) -> Any:
        warp_net = self._base.warp_net
        proxy = getattr(warp_net, "model", None)
        if (
            not self._enabled
            or warp_net.model_type != "tensorrt"
            or not isinstance(proxy, FastTRTProxy)
        ):
            return self._base(f_s, x_s, x_d)

        inputs = {"feature_3d": f_s, "kp_source": x_s, "kp_driving": x_d}
        reuse_fs = f_s is self._cached_fs_ref
        first_init = proxy.setup_partial(
            inputs,
            skip_copy_keys={"feature_3d"} if reuse_fs else None,
        )
        if first_init or not reuse_fs:
            self._cached_fs_ref = f_s

        inner = proxy._trt
        can_zero_copy = (
            "out" in inner.tensor_name_list
            and inner.engine.get_tensor_location("out") == trt.TensorLocation.DEVICE
        )
        skip_h2d = None if (first_init or not reuse_fs) else {"feature_3d"}

        if not can_zero_copy:
            proxy.infer_selective(skip_h2d_keys=skip_h2d, skip_d2h_keys=None, sync=True)
            return inner.buffer["out"][0].copy()

        proxy.infer_selective(skip_h2d_keys=skip_h2d, skip_d2h_keys={"out"}, sync=False)
        out_host, out_dev, out_bytes = inner.buffer["out"]
        slot = self._pool.acquire(
            self._target_device_id,
            tuple(out_host.shape),
            out_host.dtype,
            int(out_bytes),
        )
        if slot is None:
            # Aborted during shutdown; fall back safely
            checkCudaErrors(cudart.cudaStreamSynchronize(proxy._stream))
            return np.zeros(out_host.shape, dtype=out_host.dtype)

        ensure_cuda_device(proxy.device_id)
        try:
            if proxy.device_id == self._target_device_id:
                checkCudaErrors(
                    cudart.cudaMemcpyAsync(
                        slot.dev_ptr,
                        out_dev,
                        slot.n_bytes,
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                        stream=proxy._stream,
                    )
                )
            else:
                checkCudaErrors(
                    cudart.cudaMemcpyPeerAsync(
                        slot.dev_ptr,
                        self._target_device_id,
                        out_dev,
                        proxy.device_id,
                        slot.n_bytes,
                        stream=proxy._stream,
                    )
                )
            checkCudaErrors(cudart.cudaStreamSynchronize(proxy._stream))
            return slot
        except Exception as exc:
            slot.release()
            self._enabled = False
            print(f"[FastWarpF3D] Zero-copy transfer fallback to CPU: {exc}", flush=True)
            checkCudaErrors(
                cudart.cudaMemcpyAsync(
                    out_host.ctypes.data,
                    out_dev,
                    out_bytes,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    stream=proxy._stream,
                )
            )
            checkCudaErrors(cudart.cudaStreamSynchronize(proxy._stream))
            return out_host.copy()

    def __getattr__(self, item: str) -> Any:
        return getattr(self._base, item)


class FastDecodeF3D:
    """Eliminates redundant host/PCIe copies and intermediate allocations in TRT SPADEDecoder."""

    def __init__(self, base_decode: DecodeF3D) -> None:
        self._base = base_decode
        self._using_external_dev_ptr = False

    def __call__(self, f_s: Any) -> np.ndarray:
        dec = self._base.decoder
        if dec.model_type != "tensorrt":
            if isinstance(f_s, GpuFeatureSlot):
                f_s.release()
                raise RuntimeError("GpuFeatureSlot requires TensorRT decoder.")
            return self._base(f_s)

        proxy = dec.model
        if isinstance(f_s, GpuFeatureSlot):
            try:
                if isinstance(proxy, FastTRTProxy):
                    ensure_cuda_device(proxy.device_id)
                    proxy.ensure_io_layout({"feature": (f_s.shape, f_s.dtype)})
                    proxy._trt.context.set_tensor_address("feature", f_s.dev_ptr)
                    self._using_external_dev_ptr = True
                    proxy.infer_selective(skip_h2d_keys={"feature"}, skip_d2h_keys=None, sync=True)
                    chw = proxy.buffer["output"][0][0]
                else:
                    raise RuntimeError("GpuFeatureSlot requires FastTRTProxy decoder.")
            finally:
                f_s.release()
        else:
            if isinstance(proxy, FastTRTProxy):
                ensure_cuda_device(proxy.device_id)
                proxy.setup({"feature": f_s})
                if self._using_external_dev_ptr and "feature" in proxy.buffer:
                    dev_ptr = proxy.buffer["feature"][1]
                    if dev_ptr is not None:
                        proxy._trt.context.set_tensor_address("feature", dev_ptr)
                    self._using_external_dev_ptr = False
                proxy.infer()
                chw = proxy.buffer["output"][0][0]
            else:
                dec.model.setup({"feature": f_s})
                dec.model.infer()
                chw = dec.model.buffer["output"][0][0]

        np.clip(chw, 0.0, 1.0, out=chw)
        chw *= np.float32(255.0)
        return np.ascontiguousarray(np.transpose(chw, (1, 2, 0)), dtype=np.float32)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._base, item)


class FastPutBack:
    """Caches warped blend mask per (h, w, M_c2o) for static image avatars."""

    def __init__(self, base_putback: PutBack) -> None:
        self._base = base_putback
        self._mask_cache: dict[tuple[int, int, bytes], np.ndarray] = {}

    def __call__(self, frame_rgb: np.ndarray, render_image: np.ndarray, M_c2o: np.ndarray) -> np.ndarray:
        h, w = frame_rgb.shape[:2]
        m_mat = M_c2o[:2, :]
        key = (h, w, m_mat.tobytes())
        mask_warped = self._mask_cache.get(key)
        if mask_warped is None:
            mask_warped = cv2.warpAffine(
                self._base.mask_ori_float, m_mat, dsize=(w, h), flags=cv2.INTER_LINEAR
            ).clip(0, 1)
            if len(self._mask_cache) >= 64:
                self._mask_cache.clear()
            self._mask_cache[key] = mask_warped

        frame_warped = cv2.warpAffine(
            render_image, m_mat, dsize=(w, h), flags=cv2.INTER_LINEAR
        )
        result_buffer = np.empty((h, w, 3), dtype=np.uint8)
        blend_images_cy(mask_warped, frame_warped, frame_rgb, result_buffer)
        return result_buffer


def _wrap_trt_tree(root: Any, device_id: int, visited: set[int] | None = None) -> None:
    """Recursively wrap any TRTWrapper attribute (`model_type == 'tensorrt'`) in FastTRTProxy."""
    if root is None:
        return
    if visited is None:
        visited = set()
    oid = id(root)
    if oid in visited:
        return
    visited.add(oid)

    if getattr(root, "model_type", None) == "tensorrt" and hasattr(root, "model"):
        if not isinstance(root.model, FastTRTProxy):
            root.model = FastTRTProxy(root.model, device_id=device_id)
        return

    for val in vars(root).values() if hasattr(root, "__dict__") else ():
        if hasattr(val, "__dict__"):
            _wrap_trt_tree(val, device_id, visited)


def resolve_gpu_map(gpu_split: str | None, device_count: int) -> dict[str, int]:
    """Map Ditto stages onto available CUDA devices."""
    mode = (gpu_split or os.getenv("DITTO_GPU_SPLIT", "auto")).strip().lower()
    if device_count < 2 or mode == "single":
        return {
            "avatar_registrar": 0,
            "wav2feat": 0,
            "audio2motion": 0,
            "motion_stitch": 0,
            "warp_f3d": 0,
            "decode_f3d": 0,
        }
    if mode in ("auto", "decode1"):
        return {
            "avatar_registrar": 0,
            "wav2feat": 0,
            "audio2motion": 0,
            "motion_stitch": 0,
            "warp_f3d": 0,
            "decode_f3d": 1,
        }
    if mode == "decode_lmdm1":
        return {
            "avatar_registrar": 0,
            "wav2feat": 0,
            "audio2motion": 1,
            "motion_stitch": 0,
            "warp_f3d": 0,
            "decode_f3d": 1,
        }
    if mode == "warp_decode1":
        return {
            "avatar_registrar": 0,
            "wav2feat": 0,
            "audio2motion": 0,
            "motion_stitch": 0,
            "warp_f3d": 1,
            "decode_f3d": 1,
        }
    raise ValueError(f"Unknown DITTO_GPU_SPLIT mode: {mode}")


class RealtimeStreamSDK(StreamSDK):
    """Streaming-ready StreamSDK with FastTRTProxy, dual-GPU splitting, caching, and profiling."""

    def __init__(self, cfg_pkl: str, data_root: str, gpu_split: str | None = None, **kwargs: Any) -> None:
        device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.gpu_map = resolve_gpu_map(gpu_split, device_count)

        [
            avatar_registrar_cfg,
            condition_handler_cfg,
            lmdm_cfg,
            stitch_network_cfg,
            warp_network_cfg,
            decoder_cfg,
            wav2feat_cfg,
            default_kwargs,
        ] = parse_cfg(cfg_pkl, data_root, kwargs)

        self.default_kwargs = default_kwargs

        with CudaDeviceGuard(self.gpu_map["avatar_registrar"]):
            self.avatar_registrar = AvatarRegistrar(**avatar_registrar_cfg)
        self.condition_handler = ConditionHandler(**condition_handler_cfg)
        with CudaDeviceGuard(self.gpu_map["audio2motion"]):
            self.audio2motion = Audio2Motion(lmdm_cfg)
        with CudaDeviceGuard(self.gpu_map["motion_stitch"]):
            self.motion_stitch = MotionStitch(stitch_network_cfg)
        with CudaDeviceGuard(self.gpu_map["warp_f3d"]):
            self.warp_f3d = WarpF3D(warp_network_cfg)
        with CudaDeviceGuard(self.gpu_map["decode_f3d"]):
            self.decode_f3d = DecodeF3D(decoder_cfg)
        with CudaDeviceGuard(self.gpu_map["wav2feat"]):
            self.wav2feat = Wav2Feat(**wav2feat_cfg)

        self.putback = FastPutBack(PutBack())

        # Upgrade all TRTWrapper models to FastTRTProxy (zero-realloc, dedicated streams, GPU binding)
        _wrap_trt_tree(self.avatar_registrar, self.gpu_map["avatar_registrar"])
        _wrap_trt_tree(self.wav2feat, self.gpu_map["wav2feat"])
        _wrap_trt_tree(self.audio2motion, self.gpu_map["audio2motion"])
        _wrap_trt_tree(self.motion_stitch, self.gpu_map["motion_stitch"])
        _wrap_trt_tree(self.warp_f3d, self.gpu_map["warp_f3d"])
        _wrap_trt_tree(self.decode_f3d, self.gpu_map["decode_f3d"])

        if self.gpu_map["warp_f3d"] != self.gpu_map["decode_f3d"]:
            try_enable_peer_access(self.gpu_map["warp_f3d"], self.gpu_map["decode_f3d"])

        zero_copy_enabled = (
            os.getenv("DITTO_ZERO_COPY", "1").strip() not in {"0", "false", "no"}
            and getattr(getattr(self.decode_f3d, "decoder", None), "model_type", None) == "tensorrt"
        )
        self._feature_pool = GpuFeaturePool(max_slots=int(os.getenv("DITTO_GPU_FEATURE_SLOTS", "8")))
        self.warp_f3d = FastWarpF3D(
            self.warp_f3d,
            target_device_id=self.gpu_map["decode_f3d"],
            pool=self._feature_pool,
            enabled=zero_copy_enabled,
        )
        self.decode_f3d = FastDecodeF3D(self.decode_f3d)

        self._avatar_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._zero_feat_cache: dict[int, np.ndarray] = {}
        self._cache_lock = threading.Lock()
        self.frame_queue: queue.Queue[FramePacket | None] = queue.Queue(maxsize=256)
        self.stage_stats: dict[str, StageStats] = {}
        self._orig_components: dict[str, Any] = {
            "wav2feat": self.wav2feat,
            "audio2motion": self.audio2motion,
            "motion_stitch": self.motion_stitch,
            "warp_f3d": self.warp_f3d,
            "decode_f3d": self.decode_f3d,
            "putback": self.putback,
        }

    def reset_stats(self) -> dict[str, StageStats]:
        names = ("wav2feat", "audio2motion", "motion_stitch", "warp_f3d", "decode_f3d", "putback", "jpeg_encode")
        self.stage_stats = {name: StageStats() for name in names}
        return self.stage_stats

    def _enable_profiling(self, enabled: bool) -> None:
        if not enabled:
            for name, orig in self._orig_components.items():
                setattr(self, name, orig)
            self.stage_stats = {}
            return
        stats = self.reset_stats()
        for name, orig in self._orig_components.items():
            setattr(self, name, _TimedCallable(orig, stats[name]))

    def get_cached_source_info(
        self,
        source_path: str,
        max_size: int = 1920,
        template_n_frames: int = -1,
        crop_scale: float = 2.3,
        crop_vx_ratio: float = 0.0,
        crop_vy_ratio: float = -0.125,
        crop_flag_do_rot: bool = True,
        smo_k_s: int = 13,
    ) -> tuple[dict[str, Any], bool]:
        key = (
            str(source_path),
            int(max_size),
            int(template_n_frames),
            float(crop_scale),
            float(crop_vx_ratio),
            float(crop_vy_ratio),
            bool(crop_flag_do_rot),
            int(smo_k_s),
        )
        with self._cache_lock:
            cached = self._avatar_cache.get(key)
        if cached is not None:
            return copy.copy(cached), True

        source_info = self.avatar_registrar(
            source_path,
            max_dim=max_size,
            n_frames=template_n_frames,
            crop_scale=crop_scale,
            crop_vx_ratio=crop_vx_ratio,
            crop_vy_ratio=crop_vy_ratio,
            crop_flag_do_rot=crop_flag_do_rot,
        )
        if len(source_info["x_s_info_lst"]) > 1 and smo_k_s > 1:
            source_info["x_s_info_lst"] = smooth_x_s_info_lst(
                source_info["x_s_info_lst"], smo_k=smo_k_s
            )

        with self._cache_lock:
            self._avatar_cache[key] = source_info
        return copy.copy(source_info), False

    def setup(
        self,
        source_path: str,
        output_path: str = "",
        encode_jpeg: bool = True,
        jpeg_quality: int = 85,
        keep_rgb: bool = False,
        profile: bool = False,
        verbose: bool = False,
        **kwargs: Any,
    ) -> bool:
        """Initialize online worker threads with in-memory sink & cached avatar.

        Returns True if the avatar came from cache, False if freshly registered.
        """
        kwargs = self._merge_kwargs(self.default_kwargs, kwargs)
        if verbose:
            from core.atomic_components.cfg import print_cfg

            print("=" * 20, "setup kwargs", "=" * 20)
            print_cfg(**kwargs)
            print("=" * 50)

        self._enable_profiling(profile)
        self._feature_pool.reopen()
        warp_comp = self._orig_components.get("warp_f3d")
        if hasattr(warp_comp, "reset_cache"):
            warp_comp.reset_cache()

        self.max_size = kwargs.get("max_size", 1920)
        self.template_n_frames = kwargs.get("template_n_frames", -1)
        self.crop_scale = kwargs.get("crop_scale", 2.3)
        self.crop_vx_ratio = kwargs.get("crop_vx_ratio", 0)
        self.crop_vy_ratio = kwargs.get("crop_vy_ratio", -0.125)
        self.crop_flag_do_rot = kwargs.get("crop_flag_do_rot", True)
        self.smo_k_s = kwargs.get("smo_k_s", 13)

        self.emo = kwargs.get("emo", 4)
        self.eye_f0_mode = kwargs.get("eye_f0_mode", False)
        self.ch_info = kwargs.get("ch_info", None)

        self.overlap_v2 = kwargs.get("overlap_v2", 10)
        self.fix_kp_cond = kwargs.get("fix_kp_cond", 0)
        self.fix_kp_cond_dim = kwargs.get("fix_kp_cond_dim", None)
        self.sampling_timesteps = kwargs.get("sampling_timesteps", 50)
        self.online_mode = kwargs.get("online_mode", True)
        self.v_min_max_for_clip = kwargs.get("v_min_max_for_clip", None)
        self.smo_k_d = kwargs.get("smo_k_d", 3)

        self.N_d = kwargs.get("N_d", -1)
        self.use_d_keys = kwargs.get("use_d_keys", None)
        self.relative_d = kwargs.get("relative_d", True)
        self.drive_eye = kwargs.get("drive_eye", None)
        self.delta_eye_arr = kwargs.get("delta_eye_arr", None)
        self.delta_eye_open_n = kwargs.get("delta_eye_open_n", 0)
        self.fade_type = kwargs.get("fade_type", "")
        self.fade_out_keys = kwargs.get("fade_out_keys", ("exp",))
        self.flag_stitching = kwargs.get("flag_stitching", True)
        self.ctrl_info = kwargs.get("ctrl_info", dict())
        self.overall_ctrl_info = kwargs.get("overall_ctrl_info", dict())

        assert self.wav2feat.support_streaming or not self.online_mode

        n_frames = self.template_n_frames if self.template_n_frames > 0 else self.N_d
        source_info, cache_hit = self.get_cached_source_info(
            source_path=source_path,
            max_size=self.max_size,
            template_n_frames=n_frames,
            crop_scale=self.crop_scale,
            crop_vx_ratio=self.crop_vx_ratio,
            crop_vy_ratio=self.crop_vy_ratio,
            crop_flag_do_rot=self.crop_flag_do_rot,
            smo_k_s=self.smo_k_s,
        )

        self.source_info = source_info
        self.source_info_frames = len(source_info["x_s_info_lst"])

        self.condition_handler.setup(
            source_info, self.emo, eye_f0_mode=self.eye_f0_mode, ch_info=self.ch_info
        )
        x_s_info_0 = self.condition_handler.x_s_info_0
        self.audio2motion.setup(
            x_s_info_0,
            overlap_v2=self.overlap_v2,
            fix_kp_cond=self.fix_kp_cond,
            fix_kp_cond_dim=self.fix_kp_cond_dim,
            sampling_timesteps=self.sampling_timesteps,
            online_mode=self.online_mode,
            v_min_max_for_clip=self.v_min_max_for_clip,
            smo_k_d=self.smo_k_d,
        )

        is_image_flag = source_info["is_image_flag"]
        x_s_info = source_info["x_s_info_lst"][0]
        self.motion_stitch.setup(
            N_d=self.N_d,
            use_d_keys=self.use_d_keys,
            relative_d=self.relative_d,
            drive_eye=self.drive_eye,
            delta_eye_arr=self.delta_eye_arr,
            delta_eye_open_n=self.delta_eye_open_n,
            fade_out_keys=self.fade_out_keys,
            fade_type=self.fade_type,
            flag_stitching=self.flag_stitching,
            is_image_flag=is_image_flag,
            x_s_info=x_s_info,
            d0=None,
            ch_info=self.ch_info,
            overall_ctrl_info=self.overall_ctrl_info,
        )

        # In-memory sink replaces disk VideoWriterByImageIO
        self.output_path = output_path
        self.tmp_output_path = ""
        self.frame_queue = queue.Queue(maxsize=256)
        self.writer = InMemoryFrameSink(
            self.frame_queue,
            encode_jpeg=encode_jpeg,
            jpeg_quality=jpeg_quality,
            keep_rgb=keep_rgb,
            stats=self.stage_stats if profile else None,
        )
        self.writer_pbar = _NoOpPbar()

        if self.online_mode:
            cached_zero = self._zero_feat_cache.get(self.overlap_v2)
            if cached_zero is None:
                cached_zero = self.wav2feat.wav2feat(
                    np.zeros((self.overlap_v2 * 640,), dtype=np.float32), sr=16000
                ).copy()
                self._zero_feat_cache[self.overlap_v2] = cached_zero
            self.audio_feat = cached_zero.copy()
            assert len(self.audio_feat) == self.overlap_v2
        else:
            self.audio_feat = np.zeros((0, self.wav2feat.feat_dim), dtype=np.float32)
        self.cond_idx_start = 0 - len(self.audio_feat)

        QUEUE_MAX_SIZE = 100
        self.worker_exception = None
        self.stop_event = threading.Event()

        self.audio2motion_queue = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        self.motion_stitch_queue = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        self.warp_f3d_queue = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        self.decode_f3d_queue = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        self.putback_queue = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        self.writer_queue = queue.Queue(maxsize=QUEUE_MAX_SIZE)

        self.thread_list = [
            threading.Thread(target=self.audio2motion_worker, daemon=True),
            threading.Thread(target=self.motion_stitch_worker, daemon=True),
            threading.Thread(target=self.warp_f3d_worker, daemon=True),
            threading.Thread(target=self.decode_f3d_worker, daemon=True),
            threading.Thread(target=self.putback_worker, daemon=True),
            threading.Thread(target=self.writer_worker, daemon=True),
        ]
        for thread in self.thread_list:
            thread.start()

        return cache_hit

    def warmup_online_state(self) -> None:
        """Feed silent warmup chunks so the first real speech chunk emits frames immediately.

        Ditto's online audio2motion worker skips emitting frames on its very first
        diffusion pass (initializing d0). Pre-running valid_clip_len silent frames
        removes ~400 ms of first-turn latency.
        """
        if not self.online_mode:
            return
        valid_len = self.audio2motion.valid_clip_len
        chunk_frames = 5
        num_chunks = max(1, math.ceil(valid_len / chunk_frames))
        silent_chunk = np.zeros((int(sum((3, 5, 2)) * 0.04 * 16000) + 80,), dtype=np.float32)
        for _ in range(num_chunks):
            self.run_chunk(silent_chunk, (3, 5, 2))

        deadline = time.perf_counter() + 5.0
        while self.motion_stitch.d0 is None and not self.stop_event.is_set():
            if time.perf_counter() > deadline:
                break
            time.sleep(0.005)

    def render_idle_loop_jpegs(
        self,
        source_path: str,
        max_size: int = 720,
        jpeg_quality: int = 80,
        num_frames: int = 64,
    ) -> list[bytes]:
        """Render a seamless Talking-Tom-style idle blink + subtle micro-sway loop."""
        source_info, _ = self.get_cached_source_info(source_path, max_size=max_size)
        is_image_flag = bool(source_info["is_image_flag"])
        x_s_info = source_info["x_s_info_lst"][0]
        f_s = source_info["f_s_lst"][0]
        img_rgb = source_info["img_rgb_lst"][0]
        M_c2o = source_info["M_c2o_lst"][0]

        delta_eye_arr = self.default_kwargs.get("delta_eye_arr")
        self.motion_stitch.setup(
            N_d=num_frames,
            use_d_keys=None,
            relative_d=True,
            drive_eye=False,
            delta_eye_arr=None,
            delta_eye_open_n=0,
            fade_out_keys=(),
            fade_type="",
            flag_stitching=self.default_kwargs.get("flag_stitching", True),
            is_image_flag=is_image_flag,
            x_s_info=x_s_info,
            d0=x_s_info,
            ch_info=None,
            overall_ctrl_info=None,
        )

        blink_start = max(0, min(num_frames - 16, 22))
        eye_idx = [11, 13, 15, 16, 18]
        frames: list[bytes] = []

        for i in range(num_frames):
            theta = 2.0 * math.pi * i / num_frames
            x_d_info = {
                k: (v.copy() if isinstance(v, np.ndarray) else v)
                for k, v in x_s_info.items()
            }
            # Subtle breathing vertical translation (wraps smoothly over period)
            if "t" in x_d_info and isinstance(x_d_info["t"], np.ndarray):
                t_flat = x_d_info["t"].reshape(-1)
                if len(t_flat) >= 2:
                    t_flat[1] += np.float32(0.004 * math.sin(2.0 * theta))

            # Natural 15-frame eye blink while leaving mouth keypoints untouched
            if delta_eye_arr is not None and blink_start <= i < blink_start + len(delta_eye_arr):
                b_idx = i - blink_start
                exp_view = x_d_info["exp"].reshape(-1, 21, 3)
                eye_delta = delta_eye_arr[b_idx].reshape(1, 21, 3)
                exp_view[:, eye_idx, :] += eye_delta[:, eye_idx, :]

            ctrl_kwargs = {
                "delta_yaw": float(1.6 * math.sin(theta)),
                "delta_pitch": float(0.9 * math.sin(2.0 * theta + 0.4)),
                "delta_roll": float(1.1 * math.sin(theta + 1.0)),
            }
            x_s, x_d = self.motion_stitch(x_s_info, x_d_info, **ctrl_kwargs)
            f_3d = self.warp_f3d(f_s, x_s, x_d)
            render_img = self.decode_f3d(f_3d)
            res_rgb = self.putback(img_rgb, render_img, M_c2o)
            res_bgr = cv2.cvtColor(res_rgb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(
                ".jpg", res_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
            )
            if not ok:
                raise RuntimeError(f"Failed to encode idle loop frame {i}: {source_path}")
            frames.append(buf.tobytes())

        return frames

    def abort(self) -> None:
        """Immediately stop worker threads (used for barge-in / interruption)."""
        self.stop_event.set()
        self._feature_pool.close()
        for q in (
            self.audio2motion_queue,
            self.motion_stitch_queue,
            self.warp_f3d_queue,
            self.decode_f3d_queue,
            self.putback_queue,
            self.writer_queue,
        ):
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        for thread in self.thread_list:
            thread.join(timeout=2.0)
        # Release any pooled GPU feature slots left in decode_f3d_queue during interruption
        while True:
            try:
                rem = self.decode_f3d_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(rem, (list, tuple)) and len(rem) >= 2 and isinstance(rem[1], GpuFeatureSlot):
                rem[1].release()
        self._feature_pool.reopen()
        try:
            self.frame_queue.put_nowait(None)
        except queue.Full:
            pass

    def get_stage_summary(self) -> dict[str, dict[str, float | int]]:
        return {name: stat.summary() for name, stat in self.stage_stats.items()}
