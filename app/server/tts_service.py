"""Streaming Sarvam AI Bulbul Text-to-Speech adapter emitting 16 kHz mono float32 chunks for Ditto."""

from __future__ import annotations

import os
import re
from typing import AsyncIterator

import httpx
import numpy as np

from app.server.audio_buffer import TARGET_SR, pcm16_bytes_to_float32


SARVAM_TTS_STREAM_URL = "https://api.sarvam.ai/text-to-speech/stream"
_HTTP_CLIENT: httpx.AsyncClient | None = None


def _get_tts_http_client() -> httpx.AsyncClient:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        _HTTP_CLIENT = httpx.AsyncClient(
            timeout=60.0,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )
    return _HTTP_CLIENT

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
    {"id": "shreya", "label": "Shreya (Female)", "provider": "sarvam"},
    {"id": "ishita", "label": "Ishita (Female)", "provider": "sarvam"},
    {"id": "tanya", "label": "Tanya (Female)", "provider": "sarvam"},
    {"id": "shruti", "label": "Shruti (Female)", "provider": "sarvam"},
    {"id": "suhani", "label": "Suhani (Female)", "provider": "sarvam"},
    {"id": "roopa", "label": "Roopa (Female)", "provider": "sarvam"},
    {"id": "kavitha", "label": "Kavitha (Female)", "provider": "sarvam"},
    {"id": "rupali", "label": "Rupali (Female)", "provider": "sarvam"},
    {"id": "amit", "label": "Amit (Male)", "provider": "sarvam"},
    {"id": "dev", "label": "Dev (Male)", "provider": "sarvam"},
    {"id": "ashutosh", "label": "Ashutosh (Male)", "provider": "sarvam"},
    {"id": "kabir", "label": "Kabir (Male)", "provider": "sarvam"},
    {"id": "aayan", "label": "Aayan (Male)", "provider": "sarvam"},
    {"id": "advait", "label": "Advait (Male)", "provider": "sarvam"},
    {"id": "anand", "label": "Anand (Male)", "provider": "sarvam"},
    {"id": "tarun", "label": "Tarun (Male)", "provider": "sarvam"},
    {"id": "sunny", "label": "Sunny (Male)", "provider": "sarvam"},
    {"id": "mani", "label": "Mani (Male)", "provider": "sarvam"},
    {"id": "gokul", "label": "Gokul (Male)", "provider": "sarvam"},
    {"id": "vijay", "label": "Vijay (Male)", "provider": "sarvam"},
    {"id": "mohit", "label": "Mohit (Male)", "provider": "sarvam"},
    {"id": "rehan", "label": "Rehan (Male)", "provider": "sarvam"},
    {"id": "soham", "label": "Soham (Male)", "provider": "sarvam"},
    {"id": "ratan", "label": "Ratan (Male)", "provider": "sarvam"},
    {"id": "varun", "label": "Varun (Male)", "provider": "sarvam"},
    {"id": "manan", "label": "Manan (Male)", "provider": "sarvam"},
    {"id": "sumit", "label": "Sumit (Male)", "provider": "sarvam"},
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


def _strip_optional_wav_header(buf: bytearray) -> bool:
    """If stream begins with a RIFF/WAVE header, advance past the 'data' chunk header."""
    if len(buf) < 4:
        return True  # Need more bytes to inspect magic
    if not buf.startswith(b"RIFF"):
        return True  # Raw headerless linear16 PCM
    data_idx = buf.find(b"data", 12)
    if data_idx == -1:
        return len(buf) >= 256  # Wait briefly unless malformed
    header_end = data_idx + 8
    if len(buf) < header_end:
        return False
    del buf[:header_end]
    return True


async def _sarvam_linear16_stream(
    text: str,
    speaker: str,
    language_code: str,
    api_key: str,
    chunk_bytes: int = 1600,  # 800 samples = 50 ms @ 16 kHz PCM16 LE
) -> AsyncIterator[np.ndarray]:
    tts_model = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3").strip() or "bulbul:v3"
    valid_speakers = {v["id"] for v in BUILTIN_SARVAM_VOICES}
    chosen_speaker = speaker if speaker in valid_speakers else os.getenv("SARVAM_TTS_SPEAKER", "shubh")
    payload = {
        "text": text[:3400],
        "target_language_code": language_code,
        "model": tts_model,
        "speaker": chosen_speaker,
        "output_audio_codec": "linear16",
        "speech_sample_rate": TARGET_SR,
    }

    client = _get_tts_http_client()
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

        buf = bytearray()
        header_checked = False
        async for chunk in resp.aiter_bytes(chunk_bytes):
            if not chunk:
                continue
            buf.extend(chunk)
            if not header_checked:
                if not _strip_optional_wav_header(buf):
                    continue
                header_checked = True
            while len(buf) >= chunk_bytes:
                usable = (chunk_bytes // 2) * 2
                raw = bytes(buf[:usable])
                del buf[:usable]
                yield pcm16_bytes_to_float32(raw)

        if not header_checked and buf:
            _strip_optional_wav_header(buf)
        rem = (len(buf) // 2) * 2
        if rem > 0:
            yield pcm16_bytes_to_float32(bytes(buf[:rem]))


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

    async for arr in _sarvam_linear16_stream(clean, speaker, target_lang, api_key):
        yield arr
