"""Conversational AI pipeline powered end-to-end by Sarvam AI (STT -> LLM -> TTS)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path
import re
from typing import Any, AsyncIterator, Callable
import wave

import httpx
import numpy as np

from app.server.knowledge_base import KnowledgeBase
from app.server.tts_service import synthesize_text_stream


REPO_ROOT = Path(__file__).resolve().parents[2]
kb = KnowledgeBase(
    default_json_path=REPO_ROOT / "app" / "data" / "knowledge_base.json",
    custom_dir=REPO_ROOT / "tmp" / "uploads" / "kb",
)

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_CHAT_URL = "https://api.sarvam.ai/v1/chat/completions"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, realistic AI tutor and avatar assistant grounded in the provided knowledge base "
    "(SCERT Kerala Standard IX Social Science I). "
    "Answer accurately in 1 to 2 clear, concise spoken sentences. "
    "Avoid markdown formatting, bullet lists, or emojis because your reply is spoken aloud."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_FIRST_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?,;:])\s+|\n+")
_AI_HTTP_CLIENT: httpx.AsyncClient | None = None


def _get_ai_http_client() -> httpx.AsyncClient:
    global _AI_HTTP_CLIENT
    if _AI_HTTP_CLIENT is None or _AI_HTTP_CLIENT.is_closed:
        _AI_HTTP_CLIENT = httpx.AsyncClient(
            timeout=60.0,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )
    return _AI_HTTP_CLIENT


def resolve_sarvam_api_key(api_key_override: str | None = None) -> str:
    api_key = (api_key_override or "").strip() or os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "SARVAM_API_KEY is missing. Enter your Sarvam AI API key in AI & Voice settings or set SARVAM_API_KEY on the server."
        )
    return api_key


def pcm16_to_wav_bytes(pcm16_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)
    return buf.getvalue()


def get_provider_status() -> dict[str, Any]:
    """Report Sarvam AI STT/LLM/TTS readiness without exposing API keys."""
    sarvam_ok = bool(os.getenv("SARVAM_API_KEY", "").strip())
    return {
        "llm_default": "sarvam",
        "stt_default": "sarvam",
        "llm_providers": [
            {"id": "sarvam", "label": "Sarvam AI (sarvam-105b-conversations)", "configured": sarvam_ok},
        ],
        "stt_providers": [
            {"id": "sarvam", "label": "Sarvam AI Saaras v4 (STT)", "configured": sarvam_ok},
        ],
    }


@dataclass
class ConversationSession:
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_turns: int = 10
    messages: list[dict[str, str]] = field(default_factory=list)

    def append(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        max_msgs = self.max_turns * 2
        if len(self.messages) > max_msgs:
            self.messages = self.messages[-max_msgs:]

    def clear(self) -> None:
        self.messages.clear()

    def build_messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system_prompt}, *self.messages]


async def transcribe_audio(
    pcm16_bytes: bytes,
    sample_rate: int = 16000,
    provider: str | None = None,
    language_code: str | None = None,
    api_key_override: str | None = None,
) -> str:
    """Transcribe raw 16-bit mono PCM audio using Sarvam AI Saaras Speech-to-Text."""
    if not pcm16_bytes:
        return ""

    chosen = (provider or "sarvam").lower()
    if chosen != "sarvam":
        raise RuntimeError(f"Unsupported STT provider '{chosen}'; only 'sarvam' is enabled.")

    api_key = resolve_sarvam_api_key(api_key_override)
    wav_bytes = pcm16_to_wav_bytes(pcm16_bytes, sample_rate)
    stt_model = os.getenv("SARVAM_STT_MODEL", "saaras:v4").strip() or "saaras:v4"
    lang = (language_code or os.getenv("SARVAM_STT_LANGUAGE", "unknown")).strip() or "unknown"

    client = _get_ai_http_client()
    resp = await client.post(
        SARVAM_STT_URL,
        headers={"api-subscription-key": api_key},
        files={"file": ("mic.wav", wav_bytes, "audio/wav")},
        data={
            "model": stt_model,
            "mode": "transcribe",
            "language_code": lang,
        },
        timeout=45.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Sarvam STT error ({resp.status_code}): {resp.text}")
    return resp.json().get("transcript", "").strip()


async def stream_llm_tokens(
    messages: list[dict[str, str]],
    provider: str | None = None,
    model: str | None = None,
    api_key_override: str | None = None,
) -> AsyncIterator[str]:
    """Stream assistant response tokens from Sarvam AI Chat Completions with KB grounding."""
    chosen = (provider or "sarvam").lower()
    if chosen != "sarvam":
        raise ValueError(f"Unsupported LLM provider '{chosen}'; only 'sarvam' is enabled.")

    api_key = resolve_sarvam_api_key(api_key_override)
    mdl = (
        model or os.getenv("SARVAM_LLM_MODEL", "sarvam-105b-conversations")
    ).strip() or "sarvam-105b-conversations"

    # Inject retrieved Knowledge Base passages into the request messages
    user_query = messages[-1]["content"] if messages else ""
    hits = kb.search(user_query, top_k=3)
    req_messages = list(messages)
    if hits:
        kb_context = "\n\n".join(
            f"[{h['chapter']} - {h['title']}]\n{h['content']}" for h in hits
        )
        req_messages = [
            req_messages[0],
            {
                "role": "system",
                "content": f"Relevant Knowledge Base excerpts:\n{kb_context}",
            },
            *req_messages[1:],
        ]

    payload: dict[str, Any] = {
        "model": mdl,
        "messages": req_messages,
        "stream": True,
        "temperature": 0.6,
        "max_tokens": 1024,
    }
    if mdl == "sarvam-105b":
        # Turn off reasoning tokens so max_tokens goes directly to the spoken answer
        payload["reasoning_effort"] = None

    client = _get_ai_http_client()
    async with client.stream(
        "POST",
        SARVAM_CHAT_URL,
        headers={
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        },
        json=payload,
    ) as resp:
        if resp.status_code >= 400:
            body = (await resp.aread()).decode("utf-8", errors="replace")
            raise RuntimeError(f"Sarvam LLM error ({resp.status_code}): {body}")
        emitted = False
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            if "error" in chunk and chunk["error"]:
                raise RuntimeError(f"Sarvam LLM stream error: {chunk['error']}")
            choices = chunk.get("choices") or []
            if not choices:
                continue
            first = choices[0] or {}
            delta_obj = first.get("delta") or first.get("message") or {}
            delta = delta_obj.get("content")
            if delta:
                emitted = True
                yield delta
        if not emitted:
            raise RuntimeError(
                f"Sarvam LLM ({mdl}) returned no spoken content. Try switching to sarvam-105b-conversations or retrying."
            )


async def stream_llm_to_tts_audio(
    session: ConversationSession,
    user_text: str,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    tts_provider: str | None = None,
    tts_voice: str | None = None,
    on_text_delta: Callable[[str], Any] | None = None,
    on_full_reply: Callable[[str], Any] | None = None,
    cancel_event: asyncio.Event | None = None,
    api_key_override: str | None = None,
    tts_language: str | None = None,
) -> AsyncIterator[np.ndarray]:
    """Stream Sarvam LLM tokens -> natural spoken phrases -> Sarvam Bulbul TTS 16 kHz PCM chunks."""
    session.append("user", user_text)
    messages = session.build_messages()

    sentence_q: asyncio.Queue[str | None] = asyncio.Queue()
    audio_q: asyncio.Queue[np.ndarray | BaseException | None] = asyncio.Queue(maxsize=32)
    full_reply_parts: list[str] = []

    async def _produce_sentences() -> None:
        buf = ""
        flushed_any = False
        try:
            async for token in stream_llm_tokens(
                messages,
                provider=llm_provider,
                model=llm_model,
                api_key_override=api_key_override,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    break
                full_reply_parts.append(token)
                buf += token
                if on_text_delta is not None:
                    await on_text_delta(token)

                # Flush the very first clause ASAP to minimize response latency
                threshold = 28 if not flushed_any else 85
                if len(buf) >= threshold:
                    splitter = _FIRST_CLAUSE_SPLIT_RE if not flushed_any else _SENTENCE_SPLIT_RE
                    parts = splitter.split(buf)
                    if len(parts) > 1:
                        for sent in parts[:-1]:
                            s = sent.strip()
                            if s:
                                flushed_any = True
                                await sentence_q.put(s)
                        buf = parts[-1]
            tail = buf.strip()
            if tail and (cancel_event is None or not cancel_event.is_set()):
                await sentence_q.put(tail)
        except BaseException as exc:
            await audio_q.put(exc)
        finally:
            await sentence_q.put(None)
            full_reply = "".join(full_reply_parts).strip()
            if full_reply:
                session.append("assistant", full_reply)
                if on_full_reply is not None:
                    await on_full_reply(full_reply)

    async def _tts_worker() -> None:
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    break
                sentence = await sentence_q.get()
                if sentence is None:
                    break
                async for audio_chunk in synthesize_text_stream(
                    sentence,
                    provider=tts_provider,
                    voice=tts_voice,
                    language=tts_language,
                    api_key_override=api_key_override,
                ):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    await audio_q.put(audio_chunk)
        except BaseException as exc:
            await audio_q.put(exc)
        finally:
            await audio_q.put(None)

    producer = asyncio.create_task(_produce_sentences())
    tts_task = asyncio.create_task(_tts_worker())
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            item = await audio_q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        await asyncio.gather(producer, tts_task, return_exceptions=True)
