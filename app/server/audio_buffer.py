"""Audio buffering, resampling, and Ditto online chunk alignment."""

from __future__ import annotations

from typing import Iterator

import numpy as np

try:
    import soxr
except ImportError:
    soxr = None

import librosa


TARGET_SR = 16000
FRAME_SAMPLES = 640  # 16000 Hz / 25 fps = 640 samples per 40 ms frame
DEFAULT_CHUNKSIZE = (3, 5, 2)


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Convert arbitrary audio array (mono or multi-channel) to 16 kHz mono float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        # Collapse channels regardless of (N, C) or (C, N)
        axis = 1 if arr.shape[1] <= 8 else 0
        arr = np.mean(arr, axis=axis, dtype=np.float32)

    if orig_sr == TARGET_SR or len(arr) == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)

    if soxr is not None:
        arr = soxr.resample(arr, orig_sr, TARGET_SR)
    else:
        arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=TARGET_SR)
    return np.ascontiguousarray(arr, dtype=np.float32)


def pcm16_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert little-endian 16-bit signed PCM bytes into float32 in [-1.0, 1.0]."""
    if not pcm_bytes:
        return np.zeros((0,), dtype=np.float32)
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return np.ascontiguousarray(samples, dtype=np.float32)


class StreamingAudioChunker:
    """Buffers streaming 16 kHz audio and emits Ditto sliding windows.

    For chunksize=(3, 5, 2):
    - hop_len = 5 * 640 = 3200 samples (200 ms)
    - split_len = (3 + 5 + 2) * 640 + 80 = 6480 samples (405 ms)
    - leading_pad = 3 * 640 = 1920 samples (120 ms)
    """

    def __init__(self, chunksize: tuple[int, int, int] = DEFAULT_CHUNKSIZE) -> None:
        self.chunksize = tuple(chunksize)
        self.hop_len = self.chunksize[1] * FRAME_SAMPLES
        self.split_len = int(sum(self.chunksize) * 0.04 * TARGET_SR) + 80
        self.leading_pad = self.chunksize[0] * FRAME_SAMPLES
        self._buffer = np.zeros((self.leading_pad,), dtype=np.float32)
        self._emitted_chunks = 0
        self._total_audio_samples = 0

    def reset(self) -> None:
        self._buffer = np.zeros((self.leading_pad,), dtype=np.float32)
        self._emitted_chunks = 0
        self._total_audio_samples = 0

    def push(self, audio_16k: np.ndarray) -> Iterator[np.ndarray]:
        """Append 16 kHz mono float32 audio and yield ready sliding-window chunks."""
        if len(audio_16k) == 0:
            return
        chunk = np.asarray(audio_16k, dtype=np.float32)
        self._total_audio_samples += len(chunk)
        self._buffer = np.concatenate((self._buffer, chunk), axis=0)

        while len(self._buffer) >= self.split_len:
            window = self._buffer[: self.split_len]
            self._buffer = self._buffer[self.hop_len :]
            self._emitted_chunks += 1
            yield window

    def flush(self) -> Iterator[np.ndarray]:
        """Pad and emit any remaining buffered audio at the end of an utterance."""
        if len(self._buffer) == 0:
            return
        # Drain full hop steps until only the trailing tail (< hop_len) remains
        while len(self._buffer) > 0:
            if len(self._buffer) >= self.split_len:
                window = self._buffer[: self.split_len]
                self._buffer = self._buffer[self.hop_len :]
                self._emitted_chunks += 1
                yield window
            else:
                padded = np.pad(
                    self._buffer,
                    (0, self.split_len - len(self._buffer)),
                    mode="constant",
                )
                self._buffer = np.zeros((0,), dtype=np.float32)
                self._emitted_chunks += 1
                yield padded
                break

    @property
    def total_audio_samples(self) -> int:
        return self._total_audio_samples
