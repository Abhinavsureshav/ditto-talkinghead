"""Phase 5 verification script: test FastAPI REST endpoints and /ws/avatar binary A/V streaming."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

import httpx
import websockets
import asyncio


HEADER_STRUCT = struct.Struct(">2sBBIIII")


async def test_server(base_http: str, mode: str) -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        h = (await client.get(f"{base_http}/health")).json()
        print("[REST /health]", h)
        assert h["status"] == "ok" and h["sdk_ready"], f"Server unhealthy: {h}"

        avatars = (await client.get(f"{base_http}/api/avatars")).json()
        audios = (await client.get(f"{base_http}/api/audios")).json()
        providers = (await client.get(f"{base_http}/api/providers")).json()
        print("[REST /api/avatars]", len(avatars["avatars"]), "avatars")
        print("[REST /api/audios]", len(audios["audios"]), "audios")
        print("[REST /api/providers]", providers)

    ws_url = base_http.replace("http://", "ws://").replace("https://", "wss://") + "/ws/avatar"
    av_frames = 0
    pcm_bytes_total = 0
    jpeg_bytes_total = 0
    turn_done = None

    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
        if mode == "chat":
            req = {"type": "chat_text", "text": "Hello! Who are you?", "avatar": "custom_character.jpg"}
        elif mode == "tts":
            req = {"type": "tts_speak", "text": "Hello! Streaming text to speech is working.", "avatar": "custom_character.jpg"}
        else:
            req = {"type": "play_audio", "audio": "voice-preview.wav", "avatar": "custom_character.jpg"}
        await ws.send(json.dumps(req))

        while True:
            msg = await ws.recv()
            if isinstance(msg, bytes):
                magic, mtype, _flags, frame_idx, media_ts_ms, jpeg_len, pcm_len = HEADER_STRUCT.unpack_from(msg, 0)
                assert magic == b"DV", f"Invalid magic: {magic}"
                if mtype == 1:  # AV_FRAME
                    av_frames += 1
                    jpeg_bytes_total += jpeg_len
                    pcm_bytes_total += pcm_len
            else:
                evt = json.loads(msg)
                if evt.get("type") in ("telemetry", "status", "transcript", "turn_done", "error"):
                    print("[WS Event]", evt)
                if evt.get("type") == "turn_done":
                    turn_done = evt
                    break
                if evt.get("type") == "error":
                    raise RuntimeError(f"WebSocket error: {evt}")

    print(
        f"[WS Summary ({mode})] AV frames={av_frames} | JPEG total={jpeg_bytes_total / 1024:.1f} KB | "
        f"PCM16 total={pcm_bytes_total / 1024:.1f} KB ({pcm_bytes_total / 32000:.2f}s audio) | turn_done={turn_done}"
    )
    assert av_frames > 20, f"Expected animated AV frames, got {av_frames}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", default="file", choices=["file", "tts", "chat"])
    args = parser.parse_args()
    asyncio.run(test_server(args.url, args.mode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
