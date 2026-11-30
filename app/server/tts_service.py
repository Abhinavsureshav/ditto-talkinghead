"""Streaming Text-to-Speech adapters emitting 16 kHz mono float32 chunks for Ditto."""

from __future__ import annotations

import asyncio
import os
import re
from typing import AsyncIterator

import edge_tts
import httpx
import numpy as np

from app.server.audio_buffer import TARGET_SR, pcm16_bytes_to_float32, resample_to_16k


BUILTIN_EDGE_VOICES = [
    {"id": "en-US-JennyNeural", "label": "Jenny (US English, Female)", "provider": "edge"},
    {"id": "en-US-AriaNeural", "label": "Aria (US English, Female)", "provider": "edge"},
    {"id": "en-US-GuyNeural", "label": "Guy (US English, Male)", "provider": "edge"},
    {"id": "en-IN-NeerjaNeural", "label": "Neerja (Indian English, Female)", "provider": "edge"},
    {"id": "en-IN-PrabhatNeural", "label": "Prabhat (Indian English, Male)", "provider": "edge"},
    {"id": "en-GB-SoniaNeural", "label": "Sonia (UK English, Female)", "provider": "edge"},
]

_MARKDOWN_CLEAN_RE = re.compile(r"[`*_#>~]+")


def clean_text_for_tts(text: str) -> str:
    """Strip lightweight markdown symbols so spoken TTS stays natural."""
    cleaned = _MARKDOWN_CLEAN_RE.sub("", text)
    return " ".join(cleaned.split()).strip()


def list_tts_voices() -> dict[str, object]:
    providers = [{"id": "edge", "label": "Edge-TTS (Free)", "configured": True}]
    if os.getenv("OPENAI_API_KEY"):
        providers.append({"id": "openai", "label": "OpenAI TTS", "configured": True})
    if os.getenv("ELEVENLABS_API_KEY"):
        providers.append({"id": "elevenlabs", "label": "ElevenLabs", "configured": True})
    return {
        "default_provider": os.getenv("TTS_PROVIDER", "edge"),
        "default_voice": os.getenv("EDGE_TTS_VOICE", "en-US-JennyNeural"),
        "providers": providers,
        "voices": BUILTIN_EDGE_VOICES,
    }


async def _decode_audio_stream_ffmpeg(
    byte_iter: AsyncIterator[bytes],
    input_format: str = "mp3",
    chunk_samples: int = 1600,
) -> AsyncIterator[np.ndarray]:
    """Decode streamed compressed audio bytes (e.g. MP3) to 16 kHz float32 via ffmpeg."""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-loglevel",
        "error",
        "-f",
        input_format,
        "-i",
        "pipe:0",
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SR),
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None

    out_q: asyncio.Queue[np.ndarray | Exception | None] = asyncio.Queue()

    async def _feed_stdin() -> None:
        try:
            async for chunk in byte_iter:
                if chunk:
                    proc.stdin.write(chunk)
                    await proc.stdin.drain()
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    async def _read_stdout() -> None:
        bytes_per_chunk = chunk_samples * 4  # float32 = 4 bytes
        buf = bytearray()
        try:
            while True:
                data = await proc.stdout.read(4096)
                if not data:
                    break
                buf.extend(data)
                while len(buf) >= bytes_per_chunk:
                    raw = bytes(buf[:bytes_per_chunk])
                    del buf[:bytes_per_chunk]
                    arr = np.frombuffer(raw, dtype="<f4").copy()
                    await out_q.put(arr)
            # Flush trailing aligned samples
            rem_len = (len(buf) // 4) * 4
            if rem_len > 0:
                arr = np.frombuffer(bytes(buf[:rem_len]), dtype="<f4").copy()
                await out_q.put(arr)
        except Exception as exc:
            await out_q.put(exc)
        finally:
            await out_q.put(None)

    feed_task = asyncio.create_task(_feed_stdin())
    read_task = asyncio.create_task(_read_stdout())

    try:
        while True:
            item = await out_q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        await asyncio.gather(feed_task, read_task, return_exceptions=True)
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                proc.kill()


async def _edge_mp3_stream(text: str, voice: str) -> AsyncIterator[bytes]:
    rate = os.getenv("EDGE_TTS_RATE", "+10%")
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    ait = communicate.stream().__aiter__()
    got_audio = False
    try:
        while True:
            wait_s = 2.0 if got_audio else 12.0
            try:
                msg = await asyncio.wait_for(ait.__anext__(), timeout=wait_s)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                if got_audio:
                    break
                raise
            if msg.get("type") == "audio":
                data = msg.get("data")
                if data:
                    got_audio = True
                    yield data
    finally:
        aclose = getattr(ait, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:
                pass


async def _openai_tts_stream(text: str, voice: str) -> AsyncIterator[np.ndarray]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    model = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
    selected_voice = voice if voice in {"alloy", "ash", "ballad", "coral", "echo", "fable", "onyx", "nova", "sage", "shimmer"} else "alloy"

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream(
            "POST",
            "https://api.openai.com/v1/audio/speech",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "input": text, "voice": selected_voice, "response_format": "pcm"},
        ) as resp:
            resp.raise_for_status()
            buf = bytearray()
            async for chunk in resp.aiter_bytes(4800):
                buf.extend(chunk)
                usable = (len(buf) // 2) * 2
                if usable >= 9600:  # 200 ms @ 24 kHz PCM16
                    pcm24 = pcm16_bytes_to_float32(bytes(buf[:usable]))
                    del buf[:usable]
                    yield resample_to_16k(pcm24, 24000)
            usable = (len(buf) // 2) * 2
            if usable > 0:
                yield resample_to_16k(pcm16_bytes_to_float32(bytes(buf[:usable])), 24000)


async def _elevenlabs_tts_stream(text: str, voice: str) -> AsyncIterator[np.ndarray]:
    api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is not set.")
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", voice or "21m00Tcm4TlvDq8ikWAM")
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream?output_format=pcm_16000"

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream(
            "POST",
            url,
            headers={"xi-api-key": api_key, "Content-Type": "application/json"},
            json={"text": text, "model_id": os.getenv("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5")},
        ) as resp:
            resp.raise_for_status()
            buf = bytearray()
            async for chunk in resp.aiter_bytes(4096):
                buf.extend(chunk)
                usable = (len(buf) // 2) * 2
                if usable >= 6400:  # 200 ms @ 16 kHz PCM16
                    arr = pcm16_bytes_to_float32(bytes(buf[:usable]))
                    del buf[:usable]
                    yield arr
            usable = (len(buf) // 2) * 2
            if usable > 0:
                yield pcm16_bytes_to_float32(bytes(buf[:usable]))


async def synthesize_text_stream(
    text: str,
    provider: str | None = None,
    voice: str | None = None,
) -> AsyncIterator[np.ndarray]:
    """Stream 16 kHz float32 audio chunks for `text` using the selected TTS provider."""
    clean = clean_text_for_tts(text)
    if not clean:
        return

    chosen = (provider or os.getenv("TTS_PROVIDER", "edge")).lower()
    chosen_voice = voice or os.getenv("EDGE_TTS_VOICE", "en-US-JennyNeural")

    if chosen == "edge":
        async for arr in _decode_audio_stream_ffmpeg(_edge_mp3_stream(clean, chosen_voice), "mp3"):
            yield arr
    elif chosen == "openai":
        async for arr in _openai_tts_stream(clean, chosen_voice):
            yield arr
    elif chosen == "elevenlabs":
        async for arr in _elevenlabs_tts_stream(clean, chosen_voice):
            yield arr
    else:
        raise ValueError(f"Unsupported TTS provider: {chosen}")
