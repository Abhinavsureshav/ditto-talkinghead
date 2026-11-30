"""TensorRT runtime optimizations: zero-realloc static buffers, non-blocking CUDA streams,
pinned host DMA, and multi-GPU device binding for Ditto without modifying core/.
"""

from __future__ import annotations

import ctypes
import threading
from typing import Any

import numpy as np
import tensorrt as trt
from cuda import cudart

from core.utils.tensorrt_utils import checkCudaErrors


_THREAD_LOCAL = threading.local()


def ensure_cuda_device(device_id: int) -> None:
    """Bind the calling OS thread to `device_id` only when its CUDA device changed."""
    cur = getattr(_THREAD_LOCAL, "cuda_device", None)
    if cur != device_id:
        checkCudaErrors(cudart.cudaSetDevice(int(device_id)))
        _THREAD_LOCAL.cuda_device = int(device_id)


def reset_thread_device_cache() -> None:
    _THREAD_LOCAL.cuda_device = None


def try_enable_peer_access(src_dev: int, dst_dev: int) -> bool:
    """Enable CUDA P2P access between two GPUs when supported by topology."""
    if src_dev == dst_dev:
        return True
    try:
        can = int(checkCudaErrors(cudart.cudaDeviceCanAccessPeer(int(dst_dev), int(src_dev))))
        if not can:
            return False
        with CudaDeviceGuard(int(dst_dev)):
            err = cudart.cudaDeviceEnablePeerAccess(int(src_dev), 0)[0]
            # cudaErrorPeerAccessAlreadyEnabled == 704
            if err.value not in (0, 704):
                return False
        return True
    except Exception:
        return False


class CudaDeviceGuard:
    """Temporarily switch active CUDA device during engine creation."""

    def __init__(self, device_id: int) -> None:
        self.target = int(device_id)
        self.prev = 0

    def __enter__(self) -> "CudaDeviceGuard":
        self.prev = int(checkCudaErrors(cudart.cudaGetDevice()))
        if self.prev != self.target:
            checkCudaErrors(cudart.cudaSetDevice(self.target))
            _THREAD_LOCAL.cuda_device = self.target
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.prev != self.target:
            checkCudaErrors(cudart.cudaSetDevice(self.prev))
            _THREAD_LOCAL.cuda_device = self.prev


class FastTRTProxy:
    """Drop-in wrapper around Ditto's TRTWrapper adding:
    1. Thread-safe `cudaSetDevice(device_id)` for worker threads & dual-GPU pipelines.
    2. Dedicated `cudaStreamNonBlocking` stream (eliminating stream-0 global barriers).
    3. Static-shape GPU buffer reuse (eliminating per-frame cudaFree/cudaMalloc).
    4. Pinned host buffers for faster async H2D/D2H PCIe transfers.
    """

    def __init__(self, inner_trt: Any, device_id: int = 0) -> None:
        self._trt = inner_trt
        self.device_id = int(device_id)
        self._cached_sig: tuple[tuple[str, tuple[int, ...], Any], ...] | None = None
        self._pinned_ptrs: dict[str, int] = {}

        with CudaDeviceGuard(self.device_id):
            flags = getattr(
                getattr(cudart, "cudaStreamCreateFlags", None),
                "cudaStreamNonBlocking",
                1,
            )
            self._stream = checkCudaErrors(cudart.cudaStreamCreateWithFlags(flags))

    @property
    def buffer(self) -> Any:
        return self._trt.buffer

    def __getattr__(self, item: str) -> Any:
        return getattr(self._trt, item)

    def _free_pinned(self) -> None:
        if not self._pinned_ptrs:
            return
        try:
            with CudaDeviceGuard(self.device_id):
                for ptr in self._pinned_ptrs.values():
                    if ptr:
                        cudart.cudaFreeHost(ptr)
        except Exception:
            pass
        self._pinned_ptrs.clear()

    def _allocate_pinned_buffers(self) -> None:
        self._free_pinned()
        host_alloc_flag = getattr(cudart, "cudaHostAllocDefault", 0)
        for name in self._trt.tensor_name_list:
            buf_entry = self._trt.buffer.get(name)
            if not buf_entry:
                continue
            host_arr, _dev_ptr, n_byte = buf_entry
            if n_byte <= 0 or host_arr.size == 0:
                continue
            try:
                err, ptr = cudart.cudaHostAlloc(int(n_byte), host_alloc_flag)
                if err.value != 0 or not ptr:
                    continue
                self._pinned_ptrs[name] = ptr
                c_buf = (ctypes.c_uint8 * int(n_byte)).from_address(ptr)
                pinned_arr = np.frombuffer(c_buf, dtype=host_arr.dtype).reshape(host_arr.shape)
                np.copyto(pinned_arr, host_arr)
                self._trt.buffer[name][0] = pinned_arr
                if self._trt.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
                    self._trt.context.set_tensor_address(name, pinned_arr.ctypes.data)
            except Exception:
                # Fall back to standard pageable numpy buffer transparently
                continue

    def setup(self, input_data: dict[str, np.ndarray] | None = None) -> None:
        input_data = input_data or {}
        ensure_cuda_device(self.device_id)

        sig = tuple((name, tuple(data.shape), data.dtype) for name, data in input_data.items())
        if sig == self._cached_sig and self._trt.buffer:
            for name, data in input_data.items():
                dst = self._trt.buffer[name][0]
                if data.dtype == dst.dtype and data.flags["C_CONTIGUOUS"]:
                    np.copyto(dst, data)
                else:
                    np.copyto(dst, np.ascontiguousarray(data, dtype=dst.dtype))
                if self._trt.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
                    self._trt.context.set_tensor_address(name, dst.ctypes.data)
            return

        self._free_pinned()
        self._trt.setup(input_data)
        self._allocate_pinned_buffers()
        self._cached_sig = sig

    def setup_partial(
        self,
        input_data: dict[str, np.ndarray],
        skip_copy_keys: set[str] | None = None,
    ) -> bool:
        """Update only changing TRT inputs, skipping static tensors already on GPU.

        Returns True if the full buffer layout was initialized/changed (so all
        inputs still require H2D upload), or False if static keys remained valid.
        """
        ensure_cuda_device(self.device_id)
        sig = tuple((name, tuple(data.shape), data.dtype) for name, data in input_data.items())
        if sig != self._cached_sig or not self._trt.buffer:
            self.setup(input_data)
            return True

        for name, data in input_data.items():
            if skip_copy_keys and name in skip_copy_keys:
                continue
            dst = self._trt.buffer[name][0]
            if data.dtype == dst.dtype and data.flags["C_CONTIGUOUS"]:
                np.copyto(dst, data)
            else:
                np.copyto(dst, np.ascontiguousarray(data, dtype=dst.dtype))
            if self._trt.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
                self._trt.context.set_tensor_address(name, dst.ctypes.data)
        return False

    def ensure_io_layout(self, shape_map: dict[str, tuple[tuple[int, ...], Any]]) -> None:
        """Ensure static device/pinned buffers are allocated for expected input shapes."""
        ensure_cuda_device(self.device_id)
        sig = tuple((name, tuple(shape), np.dtype(dtype)) for name, (shape, dtype) in shape_map.items())
        if sig == self._cached_sig and self._trt.buffer:
            return
        dummy_inputs = {name: np.empty(shape, dtype=dtype) for name, (shape, dtype) in shape_map.items()}
        self._free_pinned()
        self._trt.setup(dummy_inputs)
        self._allocate_pinned_buffers()
        self._cached_sig = sig

    def infer(self, stream: int | None = None) -> None:
        ensure_cuda_device(self.device_id)
        target_stream = self._stream if stream is None else stream
        self._trt.infer_async(stream=target_stream)
        checkCudaErrors(cudart.cudaStreamSynchronize(target_stream))

    def infer_async(self, stream: int | None = None) -> None:
        ensure_cuda_device(self.device_id)
        target_stream = self._stream if stream is None else stream
        self._trt.infer_async(stream=target_stream)

    def infer_selective(
        self,
        skip_h2d_keys: set[str] | None = None,
        skip_d2h_keys: set[str] | None = None,
        sync: bool = True,
        stream: int | None = None,
    ) -> None:
        """Execute TRT inference while skipping H2D/D2H transfers for GPU-resident tensors."""
        ensure_cuda_device(self.device_id)
        target_stream = self._stream if stream is None else stream
        inner = self._trt

        for name in inner.tensor_name_list:
            if skip_h2d_keys and name in skip_h2d_keys:
                continue
            if (
                inner.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                and inner.engine.get_tensor_location(name) == trt.TensorLocation.DEVICE
            ):
                host_arr, dev_ptr, n_byte = inner.buffer[name]
                cudart.cudaMemcpyAsync(
                    dev_ptr,
                    host_arr.ctypes.data,
                    n_byte,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    stream=target_stream,
                )

        inner.context.execute_async_v3(target_stream)

        for name in inner.output_allocator_map:
            my_alloc = inner.context.get_output_allocator(name)
            runtime_shape = my_alloc.shape
            data_type = inner.engine.get_tensor_dtype(name)
            host_buffer = np.empty(runtime_shape, dtype=trt.nptype(data_type))
            device_buffer = my_alloc.address
            n_bytes = trt.volume(runtime_shape) * data_type.itemsize
            inner.buffer[name] = [host_buffer, device_buffer, n_bytes]

        for name in inner.tensor_name_list:
            if skip_d2h_keys and name in skip_d2h_keys:
                continue
            if (
                inner.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
                and inner.engine.get_tensor_location(name) == trt.TensorLocation.DEVICE
            ):
                host_arr, dev_ptr, n_byte = inner.buffer[name]
                cudart.cudaMemcpyAsync(
                    host_arr.ctypes.data,
                    dev_ptr,
                    n_byte,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    stream=target_stream,
                )

        if sync:
            checkCudaErrors(cudart.cudaStreamSynchronize(target_stream))

    def synchronize(self) -> None:
        ensure_cuda_device(self.device_id)
        checkCudaErrors(cudart.cudaStreamSynchronize(self._stream))

    def __del__(self) -> None:
        self._free_pinned()
        stream = getattr(self, "_stream", None)
        if stream:
            try:
                with CudaDeviceGuard(self.device_id):
                    cudart.cudaStreamDestroy(stream)
            except Exception:
                pass
            self._stream = None
