"""Streaming Sarvam AI Bulbul Text-to-Speech adapter emitting 16 kHz mono float32 chunks for Ditto."""

from __future__ import annotations

import asyncio
import os
import re
from typing import AsyncIterator

import httpx
import numpy as np

from app.server.audio_buffer import TARGET_SR


SARVAM_TTS_STREAM_URL = "https://api.sarvam.ai/text-to-speech/stream"

BUILTIN_SARVAM_VOICES = [
    {"id": "shubh", "label": "Shubh (Default · Male)", "provider": "sarvam"},
    {"id": "priya", "label": "Priya (Female)", "provider": "sarvam"},
    {"id": "aditya", "label": "Aditya (Male)", "provider": "sarvam"},
    {"id": "ritu", "label": "Ritu (Female)", "provider": "sarvam"},
    {"id": "neha", "label": "Neha (Female)", "provider": "sarvam"},
    {"id": "rahul", "label": "Rahul (Male)", "provider": "sarvam"},
    {"id": "pooja", "label": "Pooja (Female)", "provider": "sarvam"},
    {"id": "rohan", "label": "Rohan (Male)", "provider": "sarvam"},
    {"id": "simran", "label": "Simran (Female)", "provider": "sarvam"},
    {"id": "kavya", "label": "Kavya (Female)", "provider": "sarvam"},
    {"id": "amelia", "label": "Amelia (Female)", "provider": "sarvam"},
    {"id": "sophia", "label": "Sophia (Female)", "provider": "sarvam"},
    {"id": "anand", "label": "Anand (Male)", "provider": "sarvam"},
    {"id": "kavitha", "label": "Kavitha (Female)", "provider": "sarvam"},
    {"id": "gokul", "label": "Gokul (Male)", "provider": "sarvam"},
]

SUPPORTED_SARVAM_LANGUAGES = [
    {"id": "en-IN", "label": "English (India)"},
    {"id": "hi-IN", "label": "Hindi"},
    {"id": "ml-IN", "label": "Malayalam"},
    {"id": "ta-IN", "label": "Tamil"},
    {"id": "te-IN", "label": "Telugu"},
    {"id": "kn-IN", "label": "Kannada"},
    {"id": "bn-IN", "label": "Bengali"},
    {"id": "mr-IN", "label": "Marathi"},
    {"id": "gu-IN", "label": "Gujarati"},
    {"id": "pa-IN", "label": "Punjabi"},
    {"id": "od-IN", "label": "Odia"},
]

_MARKDOWN_CLEAN_RE = re.compile(r"[`*_#>~]+")

_SCRIPT_LANG_RANGES: list[tuple[int, int, str]] = [
    (0x0D00, 0x0D7F, "ml-IN"),
    (0x0900, 0x097F, "hi-IN"),
    (0x0B80, 0x0BFF, "ta-IN"),
    (0x0C00, 0x0C7F, "te-IN"),
    (0x0C80, 0x0CFF, "kn-IN"),
    (0x0980, 0x09FF, "bn-IN"),
    (0x0A80, 0x0AFF, "gu-IN"),
    (0x0A00, 0x0A7F, "pa-IN"),
    (0x0B00, 0x0B7F, "od-IN"),
]


def clean_text_for_tts(text: str) -> str:
    """Strip lightweight markdown symbols so spoken TTS stays natural."""
    cleaned = _MARKDOWN_CLEAN_RE.sub("", text)
    return " ".join(cleaned.split()).strip()


def resolve_sarvam_tts_language(text: str, requested_language: str | None = None) -> str:
    """Detect Indic script if present; otherwise use requested language or server default."""
    for ch in text:
        cp = ord(ch)
        for lo, hi, lang in _SCRIPT_LANG_RANGES:
            if lo <= cp <= hi:
                return lang
    if requested_language and requested_language.strip():
        return requested_language.strip()
    return os.getenv("SARVAM_TTS_LANGUAGE", "en-IN").strip() or "en-IN"


def list_tts_voices() -> dict[str, object]:
    configured = bool(os.getenv("SARVAM_API_KEY", "").strip())
    return {
        "default_provider": "sarvam",
        "default_voice": os.getenv("SARVAM_TTS_SPEAKER", "shubh"),
        "default_language": os.getenv("SARVAM_TTS_LANGUAGE", "en-IN"),
        "providers": [
            {"id": "sarvam", "label": "Sarvam AI Bulbul v3", "configured": configured}
        ],
        "voices": BUILTIN_SARVAM_VOICES,
        "languages": SUPPORTED_SARVAM_LANGUAGES,
    }


async def _decode_audio_stream_ffmpeg(
    byte_iter: AsyncIterator[bytes],
    input_format: str = "mp3",
    chunk_samples: int = 3200,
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
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                proc.kill()


async def _sarvam_mp3_stream(
    text: str,
    speaker: str,
    language_code: str,
    api_key: str,
) -> AsyncIterator[bytes]:
    tts_model = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3").strip() or "bulbul:v3"
    valid_speakers = {v["id"] for v in BUILTIN_SARVAM_VOICES}
    chosen_speaker = speaker if speaker in valid_speakers else os.getenv("SARVAM_TTS_SPEAKER", "shubh")
    payload = {
        "text": text[:3400],
        "target_language_code": language_code,
        "model": tts_model,
        "speaker": chosen_speaker,
        "output_audio_codec": "mp3",
        "speech_sample_rate": TARGET_SR,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream(
            "POST",
            SARVAM_TTS_STREAM_URL,
            headers={
                "api-subscription-key": api_key,
                "Content-Type": "application/json",
            },
            json=payload,
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"Sarvam TTS error ({resp.status_code}): {body}")
            async for chunk in resp.aiter_bytes(4096):
                if chunk:
                    yield chunk


async def synthesize_text_stream(
    text: str,
    provider: str | None = None,
    voice: str | None = None,
    language: str | None = None,
    api_key_override: str | None = None,
) -> AsyncIterator[np.ndarray]:
    """Stream 16 kHz float32 audio chunks for `text` using Sarvam AI Bulbul TTS."""
    clean = clean_text_for_tts(text)
    if not clean:
        return

    chosen = (provider or os.getenv("TTS_PROVIDER", "sarvam")).lower()
    if chosen != "sarvam":
        raise ValueError(f"Unsupported TTS provider '{chosen}'; only 'sarvam' is configured.")

    api_key = (api_key_override or "").strip() or os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "SARVAM_API_KEY is missing. Enter your Sarvam API key in AI & Voice settings or configure SARVAM_API_KEY on the server."
        )

    speaker = (voice or os.getenv("SARVAM_TTS_SPEAKER", "shubh")).strip().lower()
    target_lang = resolve_sarvam_tts_language(clean, language)

    async for arr in _decode_audio_stream_ffmpeg(
        _sarvam_mp3_stream(clean, speaker, target_lang, api_key),
        input_format="mp3",
    ):
        yield arr
