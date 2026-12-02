"""FastAPI & WebSocket server for real-time Ditto cloud avatar inference."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")
load_dotenv(REPO_ROOT / "app" / "cloud" / ".env")

from app.server.ai_pipeline import (
    ConversationSession,
    get_provider_status,
    kb,
    prefetch_tts_chunks,
    split_spoken_sentences,
    stream_llm_sentence_segments,
    stream_llm_to_tts_audio,
    transcribe_audio,
)
from app.server.audio_buffer import pcm16_bytes_to_float32, resample_to_16k
from app.server.session_manager import (
    MSG_IDLE_FRAME,
    DittoSessionManager,
    StreamConfig,
    pack_binary_frame,
)
from app.server.tts_service import list_tts_voices, synthesize_text_stream


manager = DittoSessionManager(REPO_ROOT)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        manager.initialize()
    except Exception as exc:
        manager._init_error = str(exc)
        print(f"[Server] Initialization warning: {exc}", flush=True)
    yield


app = FastAPI(title="Ditto Real-Time Cloud Avatar", version="0.1.0", lifespan=lifespan)

allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*").strip()
allowed_origins = (
    ["*"]
    if allowed_origins_env == "*"
    else [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=(allowed_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    return manager.health_info()


@app.get("/api/avatars")
async def get_avatars() -> dict[str, Any]:
    return {"avatars": manager.list_avatars()}


@app.get("/api/audios")
async def get_audios() -> dict[str, Any]:
    return {"audios": manager.list_audios()}


@app.get("/api/voices")
async def get_voices() -> dict[str, Any]:
    return list_tts_voices()


@app.get("/api/providers")
async def get_providers() -> dict[str, Any]:
    return {**get_provider_status(), **list_tts_voices()}


@app.get("/api/avatar/preview")
async def get_avatar_preview(
    name: str = Query("custom_character.jpg"),
    max_size: int = Query(720, ge=256, le=1920),
) -> Response:
    try:
        jpeg = manager.get_idle_jpeg(name, max_size=max_size)
        return Response(content=jpeg, media_type="image/jpeg")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/avatar/idle_loop")
async def get_avatar_idle_loop(
    name: str = Query("custom_character.jpg"),
    max_size: int = Query(720, ge=256, le=1920),
) -> Response:
    try:
        blob = await manager.get_idle_loop_blob_async(name, max_size=max_size)
        return Response(content=blob, media_type="application/octet-stream")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/kb")
async def get_kb_status() -> dict[str, Any]:
    return kb.status()


@app.post("/api/kb/text")
async def add_kb_text(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    title = str(payload.get("title") or "Custom Notes").strip()
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text content cannot be empty.")
    added = kb.add_text(title=title, text=text)
    return {"added_chunks": added, **kb.status()}


@app.post("/api/kb/upload")
async def upload_kb_file(file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        data = await file.read()
        added = kb.add_file_bytes(file.filename or "notes.txt", data)
        return {"filename": file.filename, "added_chunks": added, **kb.status()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/kb/custom")
async def clear_kb_custom() -> dict[str, Any]:
    removed = kb.clear_custom()
    return {"removed_chunks": removed, **kb.status()}


@app.post("/api/upload/avatar")
async def upload_avatar(file: UploadFile = File(...)) -> dict[str, str]:
    try:
        data = await file.read()
        saved = manager.save_uploaded_avatar(file.filename or "avatar.png", data)
        return {"name": saved.name, "status": "uploaded"}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/upload/audio")
async def upload_audio(file: UploadFile = File(...)) -> dict[str, str]:
    try:
        data = await file.read()
        saved = manager.save_uploaded_audio(file.filename or "audio.wav", data)
        return {"name": saved.name, "status": "uploaded"}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.websocket("/ws/avatar")
async def ws_avatar(websocket: WebSocket) -> None:
    await websocket.accept()
    cfg = StreamConfig()
    conversation = ConversationSession()
    active_task: asyncio.Task | None = None
    cancel_event = asyncio.Event()
    live_audio_queue: asyncio.Queue[np.ndarray | None] | None = None
    mic_pcm_buffer: bytearray | None = None
    live_sr = 16000
    mic_sr = 16000
    send_lock = asyncio.Lock()

    async def send_json_safe(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_text(json.dumps(payload))

    async def send_binary_safe(payload: bytes) -> None:
        async with send_lock:
            await websocket.send_bytes(payload)

    async def send_idle() -> None:
        try:
            idle_jpeg = manager.get_idle_jpeg(cfg.avatar_name, cfg.max_size, cfg.jpeg_quality)
            await send_binary_safe(pack_binary_frame(MSG_IDLE_FRAME, 0, 0, idle_jpeg))
        except Exception as exc:
            await send_json_safe({"type": "error", "message": f"Idle preview error: {exc}"})

    async def cancel_active_turn() -> None:
        nonlocal active_task, live_audio_queue
        cancel_event.set()
        if live_audio_queue is not None:
            try:
                live_audio_queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
        if active_task is not None and not active_task.done():
            try:
                await asyncio.wait_for(active_task, timeout=5.0)
            except asyncio.TimeoutError:
                active_task.cancel()
        active_task = None
        live_audio_queue = None
        cancel_event.clear()

    async def run_conversational_turn(
        user_text: str,
        llm_provider: str | None,
        llm_model: str | None,
        tts_provider: str | None,
        tts_voice: str | None,
        api_key_override: str | None = None,
    ) -> None:
        try:
            await send_json_safe({"type": "transcript", "role": "user", "text": user_text})

            async def _on_delta(d: str) -> None:
                await send_json_safe({"type": "llm_delta", "delta": d})

            async def _on_reply(full: str) -> None:
                await send_json_safe({"type": "transcript", "role": "assistant", "text": full})
                await send_json_safe({"type": "status", "state": "speaking"})

            total_frames = 0
            total_wall = 0.0
            first_ttff = 0.0
            seg_idx = 0
            async for seg_text, seg_audio in stream_llm_sentence_segments(
                conversation,
                user_text,
                llm_provider=llm_provider,
                llm_model=llm_model,
                tts_provider=tts_provider,
                tts_voice=tts_voice,
                on_text_delta=_on_delta,
                on_full_reply=_on_reply,
                cancel_event=cancel_event,
                api_key_override=api_key_override,
            ):
                if cancel_event.is_set():
                    break
                await send_json_safe({"type": "segment_start", "segment": seg_idx, "text": seg_text})
                summary = await manager.stream_audio_chunks(
                    seg_audio, cfg, cancel_event, send_binary_safe, send_json_safe
                )
                await send_json_safe({"type": "segment_done", "segment": seg_idx, **summary})
                total_frames += int(summary.get("frames", 0))
                total_wall += float(summary.get("wall_s", 0.0))
                if seg_idx == 0:
                    first_ttff = float(summary.get("ttff_ms", 0.0))
                seg_idx += 1

            avg_fps = round(total_frames / total_wall, 2) if total_wall > 0 else 0.0
            await send_json_safe(
                {
                    "type": "turn_done",
                    "frames": total_frames,
                    "wall_s": round(total_wall, 2),
                    "fps": avg_fps,
                    "ttff_ms": first_ttff,
                    "segments": seg_idx,
                    "cancelled": cancel_event.is_set(),
                }
            )
            await send_json_safe({"type": "status", "state": "idle", **manager.gpu_telemetry()})
            await send_idle()
        except Exception as exc:
            await send_json_safe({"type": "error", "message": str(exc)})
            await send_json_safe({"type": "status", "state": "idle"})

    await send_json_safe({"type": "status", "state": "idle", **manager.health_info()})
    await send_idle()

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                if mic_pcm_buffer is not None:
                    mic_pcm_buffer.extend(message["bytes"])
                elif live_audio_queue is not None:
                    arr = pcm16_bytes_to_float32(message["bytes"])
                    if live_sr != 16000:
                        arr = resample_to_16k(arr, live_sr)
                    await live_audio_queue.put(arr)
                continue

            text_data = message.get("text")
            if not text_data:
                continue

            data = json.loads(text_data)
            msg_type = data.get("type", "")

            if msg_type == "ping":
                is_busy = active_task is not None and not active_task.done()
                if is_busy:
                    await send_json_safe({"type": "pong", "ts": time.time()})
                else:
                    await send_json_safe({"type": "pong", "ts": time.time(), **manager.gpu_telemetry()})

            elif msg_type == "init":
                cfg.avatar_name = data.get("avatar", cfg.avatar_name)
                cfg.max_size = int(data.get("max_size", cfg.max_size))
                cfg.sampling_timesteps = int(data.get("sampling_timesteps", cfg.sampling_timesteps))
                cfg.jpeg_quality = int(data.get("jpeg_quality", cfg.jpeg_quality))
                await send_json_safe({"type": "status", "state": "idle", "avatar": cfg.avatar_name, **manager.gpu_telemetry()})
                await send_idle()

            elif msg_type == "stop":
                await cancel_active_turn()
                await send_json_safe({"type": "status", "state": "idle", **manager.gpu_telemetry()})
                await send_idle()

            elif msg_type == "play_audio":
                await cancel_active_turn()
                audio_name = data.get("audio", "voice-preview.wav")
                if "avatar" in data:
                    cfg.avatar_name = data["avatar"]
                if "max_size" in data:
                    cfg.max_size = int(data["max_size"])
                if "sampling_timesteps" in data:
                    cfg.sampling_timesteps = int(data["sampling_timesteps"])

                async def _run_file_turn(target_audio: str) -> None:
                    try:
                        await send_json_safe({"type": "status", "state": "speaking", "audio": target_audio})
                        summary = await manager.stream_audio_file(
                            target_audio, cfg, cancel_event, send_binary_safe, send_json_safe
                        )
                        await send_json_safe({"type": "turn_done", **summary})
                        await send_json_safe({"type": "status", "state": "idle", **manager.gpu_telemetry()})
                        await send_idle()
                    except Exception as exc:
                        await send_json_safe({"type": "error", "message": str(exc)})
                        await send_json_safe({"type": "status", "state": "idle"})

                active_task = asyncio.create_task(_run_file_turn(audio_name))

            elif msg_type == "audio_start":
                await cancel_active_turn()
                live_sr = int(data.get("sample_rate", 16000))
                if "avatar" in data:
                    cfg.avatar_name = data["avatar"]
                live_audio_queue = asyncio.Queue(maxsize=256)

                async def _live_iter(q: asyncio.Queue[np.ndarray | None]):
                    while True:
                        chunk = await q.get()
                        if chunk is None:
                            break
                        yield chunk

                async def _run_live_turn(q: asyncio.Queue[np.ndarray | None]) -> None:
                    try:
                        await send_json_safe({"type": "status", "state": "speaking"})
                        summary = await manager.stream_audio_chunks(
                            _live_iter(q), cfg, cancel_event, send_binary_safe, send_json_safe
                        )
                        await send_json_safe({"type": "turn_done", **summary})
                        await send_json_safe({"type": "status", "state": "idle", **manager.gpu_telemetry()})
                        await send_idle()
                    except Exception as exc:
                        await send_json_safe({"type": "error", "message": str(exc)})
                        await send_json_safe({"type": "status", "state": "idle"})

                active_task = asyncio.create_task(_run_live_turn(live_audio_queue))

            elif msg_type == "audio_end":
                if live_audio_queue is not None:
                    await live_audio_queue.put(None)
                    live_audio_queue = None

            elif msg_type == "clear_history":
                conversation.clear()
                await send_json_safe({"type": "history_cleared"})

            elif msg_type == "tts_speak":
                await cancel_active_turn()
                text = (data.get("text") or "").strip()
                if not text:
                    continue
                tts_provider = data.get("tts_provider")
                tts_voice = data.get("voice")
                if "avatar" in data:
                    cfg.avatar_name = data["avatar"]
                if "max_size" in data:
                    cfg.max_size = int(data["max_size"])
                if "sampling_timesteps" in data:
                    cfg.sampling_timesteps = int(data["sampling_timesteps"])

                async def _run_tts_turn(t: str, tp: str | None, tv: str | None) -> None:
                    try:
                        await send_json_safe({"type": "status", "state": "speaking"})
                        await send_json_safe({"type": "transcript", "role": "assistant", "text": t})
                        segments = split_spoken_sentences(t) or [t]
                        prefetched = [prefetch_tts_chunks(s, tp, tv, cancel_event) for s in segments]
                        total_frames = 0
                        total_wall = 0.0
                        first_ttff = 0.0
                        try:
                            for seg_idx, (seg_text, seg_audio) in enumerate(zip(segments, prefetched)):
                                if cancel_event.is_set():
                                    break
                                await send_json_safe({"type": "segment_start", "segment": seg_idx, "text": seg_text})
                                summary = await manager.stream_audio_chunks(
                                    seg_audio,
                                    cfg,
                                    cancel_event,
                                    send_binary_safe,
                                    send_json_safe,
                                )
                                await send_json_safe({"type": "segment_done", "segment": seg_idx, **summary})
                                total_frames += int(summary.get("frames", 0))
                                total_wall += float(summary.get("wall_s", 0.0))
                                if seg_idx == 0:
                                    first_ttff = float(summary.get("ttff_ms", 0.0))
                        finally:
                            for seg_audio in prefetched:
                                aclose = getattr(seg_audio, "aclose", None)
                                if callable(aclose):
                                    try:
                                        await aclose()
                                    except Exception:
                                        pass
                        avg_fps = round(total_frames / total_wall, 2) if total_wall > 0 else 0.0
                        await send_json_safe(
                            {
                                "type": "turn_done",
                                "frames": total_frames,
                                "wall_s": round(total_wall, 2),
                                "fps": avg_fps,
                                "ttff_ms": first_ttff,
                                "segments": len(segments),
                                "cancelled": cancel_event.is_set(),
                            }
                        )
                        await send_json_safe({"type": "status", "state": "idle", **manager.gpu_telemetry()})
                        await send_idle()
                    except Exception as exc:
                        await send_json_safe({"type": "error", "message": str(exc)})
                        await send_json_safe({"type": "status", "state": "idle"})

                active_task = asyncio.create_task(_run_tts_turn(text, tts_provider, tts_voice))

            elif msg_type == "chat_text":
                await cancel_active_turn()
                user_text = (data.get("text") or "").strip()
                if not user_text:
                    continue
                if "avatar" in data:
                    cfg.avatar_name = data["avatar"]
                if "max_size" in data:
                    cfg.max_size = int(data["max_size"])
                if "sampling_timesteps" in data:
                    cfg.sampling_timesteps = int(data["sampling_timesteps"])

                async def _chat() -> None:
                    await send_json_safe({"type": "status", "state": "thinking"})
                    await run_conversational_turn(
                        user_text,
                        data.get("llm_provider"),
                        data.get("llm_model"),
                        data.get("tts_provider"),
                        data.get("voice"),
                        api_key_override=data.get("api_key"),
                    )

                active_task = asyncio.create_task(_chat())

            elif msg_type == "mic_start":
                await cancel_active_turn()
                mic_sr = int(data.get("sample_rate", 16000))
                mic_pcm_buffer = bytearray()
                await send_json_safe({"type": "status", "state": "listening"})

            elif msg_type == "mic_end":
                raw_pcm = bytes(mic_pcm_buffer or b"")
                mic_pcm_buffer = None
                if "avatar" in data:
                    cfg.avatar_name = data["avatar"]

                async def _mic_chat() -> None:
                    try:
                        await send_json_safe({"type": "status", "state": "thinking"})
                        transcript = await transcribe_audio(
                            raw_pcm, sample_rate=mic_sr, provider=data.get("stt_provider")
                        )
                        if not transcript:
                            await send_json_safe({"type": "error", "message": "No speech detected in microphone audio."})
                            await send_json_safe({"type": "status", "state": "idle"})
                            return
                        await run_conversational_turn(
                            transcript,
                            data.get("llm_provider"),
                            data.get("llm_model"),
                            data.get("tts_provider"),
                            data.get("voice"),
                            api_key_override=data.get("api_key"),
                        )
                    except Exception as exc:
                        await send_json_safe({"type": "error", "message": str(exc)})
                        await send_json_safe({"type": "status", "state": "idle"})

                active_task = asyncio.create_task(_mic_chat())

    except WebSocketDisconnect:
        pass
    finally:
        await cancel_active_turn()


client_dir = REPO_ROOT / "app" / "client"
if (client_dir / "index.html").is_file():
    app.mount("/static", StaticFiles(directory=str(client_dir)), name="static")

    @app.get("/")
    async def serve_client() -> FileResponse:
        return FileResponse(str(client_dir / "index.html"))

    @app.get("/styles.css")
    async def serve_styles() -> FileResponse:
        return FileResponse(str(client_dir / "styles.css"), media_type="text/css")

    @app.get("/app.js")
    async def serve_script() -> FileResponse:
        return FileResponse(str(client_dir / "app.js"), media_type="application/javascript")
