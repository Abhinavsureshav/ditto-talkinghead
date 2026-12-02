"""Conversational AI pipeline: STT -> streaming LLM -> sentence-chunked TTS."""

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


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, realistic AI tutor and avatar assistant grounded in the provided knowledge base "
    "(SCERT Kerala Standard IX Social Science I). "
    "Answer clearly and informatively in 2 concise spoken sentences (around 25 to 40 words) "
    "with key facts or dates when relevant. "
    "Avoid markdown formatting, bullet lists, or emojis because your reply is spoken aloud."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def pcm16_to_wav_bytes(pcm16_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)
    return buf.getvalue()


def get_provider_status() -> dict[str, Any]:
    """Report configured STT/LLM/TTS providers without exposing API keys."""
    groq_ok = bool(os.getenv("GROQ_API_KEY", "").strip())
    openai_ok = bool(os.getenv("OPENAI_API_KEY", "").strip())
    gemini_ok = bool(os.getenv("GEMINI_API_KEY", "").strip())
    deepgram_ok = bool(os.getenv("DEEPGRAM_API_KEY", "").strip())

    llm_pref = os.getenv("LLM_PROVIDER", "").strip().lower()
    if not llm_pref:
        if groq_ok:
            llm_pref = "groq"
        elif gemini_ok:
            llm_pref = "gemini"
        elif openai_ok:
            llm_pref = "openai"
        else:
            llm_pref = "fallback"

    stt_pref = os.getenv("STT_PROVIDER", "").strip().lower()
    if not stt_pref:
        if groq_ok:
            stt_pref = "groq"
        elif openai_ok:
            stt_pref = "openai"
        elif deepgram_ok:
            stt_pref = "deepgram"
        else:
            stt_pref = "local"

    return {
        "llm_default": llm_pref,
        "stt_default": stt_pref,
        "llm_providers": [
            {"id": "groq", "label": "Groq (Llama 3.3)", "configured": groq_ok},
            {"id": "gemini", "label": "Google Gemini", "configured": gemini_ok},
            {"id": "openai", "label": "OpenAI", "configured": openai_ok},
            {"id": "fallback", "label": "Built-in Offline Fallback (Free)", "configured": True},
        ],
        "stt_providers": [
            {"id": "local", "label": "Server Whisper (Free Offline)", "configured": True},
            {"id": "browser", "label": "Browser Web Speech (Free)", "configured": True},
            {"id": "groq", "label": "Groq Whisper", "configured": groq_ok},
            {"id": "openai", "label": "OpenAI Whisper", "configured": openai_ok},
            {"id": "deepgram", "label": "Deepgram", "configured": deepgram_ok},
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


_LOCAL_WHISPER_MODEL = None


def _transcribe_local_whisper(pcm16_bytes: bytes, sample_rate: int) -> str:
    global _LOCAL_WHISPER_MODEL
    from faster_whisper import WhisperModel

    if _LOCAL_WHISPER_MODEL is None:
        model_size = os.getenv("LOCAL_WHISPER_MODEL", "tiny.en")
        _LOCAL_WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")

    audio_f32 = np.frombuffer(pcm16_bytes, dtype="<i2").astype(np.float32) / 32768.0
    if sample_rate != 16000 and len(audio_f32) > 0:
        import librosa
        audio_f32 = librosa.resample(audio_f32, orig_sr=sample_rate, target_sr=16000)
    segments, _info = _LOCAL_WHISPER_MODEL.transcribe(audio_f32, beam_size=1, vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments).strip()


async def transcribe_audio(
    pcm16_bytes: bytes,
    sample_rate: int = 16000,
    provider: str | None = None,
) -> str:
    """Transcribe raw 16-bit mono PCM audio using local Whisper or cloud STT."""
    if not pcm16_bytes:
        return ""
    chosen = (provider or get_provider_status()["stt_default"]).lower()
    if chosen == "local":
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _transcribe_local_whisper, pcm16_bytes, sample_rate)

    wav_bytes = pcm16_to_wav_bytes(pcm16_bytes, sample_rate)

    if chosen in ("groq", "openai"):
        if chosen == "groq":
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            url = "https://api.groq.com/openai/v1/audio/transcriptions"
            model = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
        else:
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            url = "https://api.openai.com/v1/audio/transcriptions"
            model = os.getenv("OPENAI_STT_MODEL", "whisper-1")
        if not api_key:
            raise RuntimeError(f"STT provider '{chosen}' selected, but API key is not configured.")

        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": ("mic.wav", wav_bytes, "audio/wav")},
                data={"model": model},
            )
            resp.raise_for_status()
            return resp.json().get("text", "").strip()

    if chosen == "deepgram":
        api_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DEEPGRAM_API_KEY is not configured.")
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                "https://api.deepgram.com/v1/listen?model=nova-2&smart_format=true",
                headers={"Authorization": f"Token {api_key}", "Content-Type": "audio/wav"},
                content=wav_bytes,
            )
            resp.raise_for_status()
            data = resp.json()
            return (
                data.get("results", {})
                .get("channels", [{}])[0]
                .get("alternatives", [{}])[0]
                .get("transcript", "")
                .strip()
            )

    raise RuntimeError(
        "No server-side STT API key configured (use Browser Mic Speech-to-Text or set GROQ_API_KEY / OPENAI_API_KEY)."
    )


def _fallback_reply(user_text: str) -> str:
    low = user_text.lower().strip()
    kb_ans = kb.concise_fallback_answer(user_text)
    if kb_ans:
        return kb_ans
    if any(g in low for g in ("hello", "hi", "hey")):
        return (
            "Hello! I am your real-time Ditto tutor with the Class 9 Social Science knowledge base loaded. "
            "Ask me anything from the textbook or add a Gemini key for open-ended chat."
        )
    if "how are you" in low:
        return "I am doing great and ready to help you study Social Science or chat live!"
    if "who are you" in low or "your name" in low:
        return "I am your interactive AI avatar powered by Ditto Talking Head and the SCERT Class 9 Social Science knowledge base."
    return (
        f"I couldn't find an exact match for '{user_text}' in the loaded knowledge base. "
        "Try asking about the Stone Age, Jainism, Buddhism, Maurya Kingdom, Gupta land grants, Indian Constitution, or Demographic Trends, "
        "or paste a free Gemini API key in AI Settings."
    )


async def stream_llm_tokens(
    messages: list[dict[str, str]],
    provider: str | None = None,
    model: str | None = None,
    api_key_override: str | None = None,
) -> AsyncIterator[str]:
    """Stream assistant response tokens from Groq, Gemini, OpenAI, or KB-grounded fallback."""
    chosen = (provider or get_provider_status()["llm_default"]).lower()

    if chosen == "fallback":
        user_query = messages[-1]["content"] if messages else ""
        yield _fallback_reply(user_query)
        return

    override = (api_key_override or "").strip()
    if chosen == "groq":
        api_key = override or os.getenv("GROQ_API_KEY", "").strip()
        url = "https://api.groq.com/openai/v1/chat/completions"
        mdl = model or os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    elif chosen == "gemini":
        api_key = override or os.getenv("GEMINI_API_KEY", "").strip()
        url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        mdl = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    elif chosen == "openai":
        api_key = override or os.getenv("OPENAI_API_KEY", "").strip()
        url = "https://api.openai.com/v1/chat/completions"
        mdl = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    else:
        raise ValueError(f"Unsupported LLM provider: {chosen}")

    if not api_key:
        yield _fallback_reply(messages[-1]["content"] if messages else "")
        return

    # Inject retrieved Knowledge Base passages cleanly into the request messages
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

    payload = {
        "model": mdl,
        "messages": req_messages,
        "stream": True,
        "temperature": 0.5,
        "max_tokens": 180,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream(
            "POST",
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        ) as resp:
            resp.raise_for_status()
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
                delta = (
                    chunk.get("choices", [{}])[0]
                    .get("delta", {})
                    .get("content")
                )
                if delta:
                    yield delta


def split_spoken_sentences(text: str, min_segment_chars: int = 35) -> list[str]:
    """Split text into natural sentence segments while keeping initials intact and merging tiny stubs."""
    raw = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    if not raw:
        return []
    merged: list[str] = []
    for piece in raw:
        if merged and re.search(r"\b[A-Z]\.$", merged[-1]):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)

    out: list[str] = []
    for piece in merged:
        if out and len(out[-1]) < min_segment_chars:
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    if len(out) > 1 and len(out[-1]) < min_segment_chars:
        out[-2] = f"{out[-2]} {out[-1]}"
        out.pop()
    return out


def prefetch_tts_chunks(
    text: str,
    tts_provider: str | None = None,
    tts_voice: str | None = None,
    cancel_event: asyncio.Event | None = None,
) -> AsyncIterator[np.ndarray]:
    """Start synthesizing TTS immediately in a background task and return its async chunk iterator."""
    q: asyncio.Queue[np.ndarray | Exception | None] = asyncio.Queue()

    async def _worker() -> None:
        try:
            async for chunk in synthesize_text_stream(text, provider=tts_provider, voice=tts_voice):
                if cancel_event is not None and cancel_event.is_set():
                    break
                await q.put(chunk)
        except Exception as exc:
            await q.put(exc)
        finally:
            await q.put(None)

    task = asyncio.create_task(_worker())

    async def _iter() -> AsyncIterator[np.ndarray]:
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    return _iter()


async def stream_llm_sentence_segments(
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
) -> AsyncIterator[tuple[str, AsyncIterator[np.ndarray]]]:
    """Yield `(sentence_text, prefetched_audio_iter)` segments cleanly for pipelined avatar speech."""
    session.append("user", user_text)
    messages = session.build_messages()

    seg_q: asyncio.Queue[tuple[str, AsyncIterator[np.ndarray]] | None] = asyncio.Queue()
    full_reply_parts: list[str] = []

    def _enqueue_sentence(sent: str) -> None:
        seg_q.put_nowait((sent, prefetch_tts_chunks(sent, tts_provider, tts_voice, cancel_event)))

    async def _produce() -> None:
        buf = ""
        first_sent = True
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

                # Emit first natural sentence early so speech starts fast; stream subsequent sentences cleanly
                parts = split_spoken_sentences(buf, min_segment_chars=35 if first_sent else 50)
                if len(parts) > 1 and _SENTENCE_SPLIT_RE.search(buf):
                    for s in parts[:-1]:
                        _enqueue_sentence(s)
                        first_sent = False
                    buf = parts[-1]

            tail = buf.strip()
            if tail and (cancel_event is None or not cancel_event.is_set()):
                _enqueue_sentence(tail)
        finally:
            seg_q.put_nowait(None)
            full_reply = "".join(full_reply_parts).strip()
            if full_reply:
                session.append("assistant", full_reply)
                if on_full_reply is not None:
                    await on_full_reply(full_reply)

    producer = asyncio.create_task(_produce())
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            item = await seg_q.get()
            if item is None:
                break
            yield item
    finally:
        if not producer.done():
            producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)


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
) -> AsyncIterator[np.ndarray]:
    """Stream LLM tokens -> split into natural sentences -> stream 16 kHz TTS chunks."""
    session.append("user", user_text)
    messages = session.build_messages()

    sentence_q: asyncio.Queue[str | None] = asyncio.Queue()
    full_reply_parts: list[str] = []

    async def _produce_sentences() -> None:
        buf = ""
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

                # Keep 1-2 sentence replies in one continuous Edge-TTS stream to avoid inter-sentence pauses
                if len(buf) >= 260:
                    parts = _SENTENCE_SPLIT_RE.split(buf)
                    if len(parts) > 1:
                        for sent in parts[:-1]:
                            s = sent.strip()
                            if s:
                                await sentence_q.put(s)
                        buf = parts[-1]
            tail = buf.strip()
            if tail and (cancel_event is None or not cancel_event.is_set()):
                await sentence_q.put(tail)
        finally:
            await sentence_q.put(None)
            full_reply = "".join(full_reply_parts).strip()
            if full_reply:
                session.append("assistant", full_reply)
                if on_full_reply is not None:
                    await on_full_reply(full_reply)

    producer = asyncio.create_task(_produce_sentences())
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            sentence = await sentence_q.get()
            if sentence is None:
                break
            async for audio_chunk in synthesize_text_stream(
                sentence, provider=tts_provider, voice=tts_voice
            ):
                if cancel_event is not None and cancel_event.is_set():
                    break
                yield audio_chunk
    finally:
        await producer
