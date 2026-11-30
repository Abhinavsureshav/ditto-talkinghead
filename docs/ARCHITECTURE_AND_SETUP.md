# Ditto Real-Time Cloud AI Avatar — Architecture & Setup Guide

## 1. Architecture Overview

This application wraps the Ditto Talking Head (`StreamSDK`) pipeline inside a decoupled **local-UI / remote-GPU** architecture designed to run at **₹0 cost** on free cloud GPUs (Kaggle `GPU T4 x2`):

```text
+-----------------------------------+        HTTPS / WSS         +--------------------------------------------+
|   Local Browser Client (Win/Mac)  | <========================> |  Cloudflare Quick Tunnel (trycloudflare)   |
|   app/client/{index.html,css,js}  |   JSON control + 20-byte   |                   |                        |
|   - Canvas + Web Audio AVSync     |   "DV" binary AV frames    |  FastAPI + Uvicorn (127.0.0.1:8000)        |
|   - Web Speech STT (free) / PCM   |                            |   - ai_pipeline.py (Fallback/Groq/Gemini)  |
+-----------------------------------+                            |   - tts_service.py (Edge-TTS 16 kHz stream)|
                                                                 |   - session_manager.py (A/V alignment)     |
                                                                 |   - streaming_sdk.py + trt_optimizer.py    |
                                                                 +---------------------+----------------------+
                                                                                       |
                                                                      +----------------+----------------+
                                                                      |                                 |
                                                                 [Tesla T4 #0]                     [Tesla T4 #1]
                                                                 HuBERT, LMDM,                     SPADEDecoder
                                                                 MotionStitch, WarpF3D             (DecodeF3D)
```

### Key Design Decisions
- **Core Isolation**: Existing Ditto files (`stream_pipeline_online.py`, `core/`, `inference.py`) remain completely untouched. All new code lives under `app/` and `docs/`.
- **20-Byte `"DV"` Binary WebSocket Protocol** (`app/server/session_manager.py`): Packs each rendered JPEG frame with its exact 40 ms (`640`-sample, 16 kHz, Int16 little-endian PCM) audio slice into a single WebSocket binary frame (`>2sBBIIII`), eliminating A/V drift over remote connections.
- **TensorRT & Dual-GPU Optimizations** (`app/server/trt_optimizer.py`, `app/server/streaming_sdk.py`):
  - `FastTRTProxy`: Reuses static GPU buffers across frames (eliminating per-frame `cudaFree`/`cudaMalloc`), creates dedicated `cudaStreamNonBlocking` CUDA streams per model, binds OS worker threads to the owning GPU via `CudaDeviceGuard`, and uses page-locked pinned host DMA.
  - `decode1` Multi-GPU Split: Dedicates Kaggle's second Tesla T4 (`GPU 1`) to `DecodeF3D` (`SPADEDecoder`) while `GPU 0` runs `Wav2Feat`, `Audio2Motion`, `MotionStitch`, and `WarpF3D`.
  - `FastPutBack` & `FastDecodeF3D`: Caches warped alpha masks for static avatars and eliminates redundant copy/clip array allocations.

---

## 2. Measured Performance (Kaggle `Tesla T4` vs `2x Tesla T4`)

Measured with `app/server/benchmark.py` using `example/realistic_avatar.png` and `example/voice-preview.wav` (`10.8s`, 16 kHz):

| Configuration | Resolution | Diffusion Steps | Sustained FPS | TTFF (ms) | RTF | Total VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline (1x Tesla T4, Phase 4) | `896×1200` | `10` | `11.85 FPS` | `530.9` | `2.265` | `2952.9 MB` |
| Baseline (1x Tesla T4, Phase 4) | `538×720` | `10` | `11.64 FPS` | `522.1` | `2.307` | `2952.9 MB` |
| Baseline (1x Tesla T4, Phase 4) | `538×720` | `6` | `11.79 FPS` | `387.9` | `2.278` | `2952.9 MB` |
| **Optimized (2x Tesla T4 `decode1`, Phase 9)** | `538×720` | `10` | **`23.39 FPS`** | **`235.3`** | **`1.148`** | `3059.8 MB` |
| **Optimized (2x Tesla T4 `decode1`, Phase 9)** | `538×720` | `6` | **`23.40 FPS`** | **`213.4`** | **`1.187`** | `3059.8 MB` |
| **Optimized (2x Tesla T4 `decode1`, Phase 9)** | `896×1200` | `6` | **`22.82 FPS`** | **`225.5`** | **`1.217`** | `3059.8 MB` |

End-to-end live browser chat over Cloudflare tunnel (`chat_text` → Edge-TTS → Ditto `538×720`) improved from `10.6 FPS` (1x T4) to **`18.3 FPS`** (2x T4).

---

## 3. Kaggle Cloud Setup (`₹0`)

### First-Time Notebook Setup
1. Create a Kaggle Notebook with **Accelerator: `GPU T4 x2`** and **Internet: `On`**.
2. Package and upload `tmp/ditto_cloud_bundle.zip` (generated locally via `python app/cloud/package_for_kaggle.py`) as a private Kaggle Dataset (e.g., `ditto-cloud-bundle`).
3. Run setup in Kaggle:
```bash
%%bash
mkdir -p /kaggle/working/ditto-talkinghead
cd /kaggle/working/ditto-talkinghead
git clone https://github.com/antgroup/ditto-talkinghead.git .
unzip -o /kaggle/input/ditto-cloud-bundle/ditto_cloud_bundle.zip -d /kaggle/working/ditto-talkinghead
bash app/cloud/setup_kaggle.sh
```
`setup_kaggle.sh` installs `cloudflared`, creates an isolated `uv` Python `3.10.16` environment at `/opt/ditto_env` (PyTorch `2.5.1+cu121`, TensorRT `8.6.1`, separate cuDNN `8.9.7.29` in `/opt/cudnn8`), downloads `ditto_cfg` + `ditto_onnx`, builds all 12 SM-7.5 T4 TensorRT engines (`checkpoints/ditto_trt_t4/`), and verifies inference.

### Persist Compiled TensorRT Engines (Recommended)
To avoid the ~27-minute ONNX→TensorRT conversion on future Kaggle sessions:
1. Save `/kaggle/working/ditto-talkinghead/checkpoints/ditto_trt_t4` as a Kaggle Dataset named **`ditto-trt-t4`**.
2. Attach `ditto-trt-t4` to future notebooks. `setup_kaggle.sh` detects `/kaggle/input/ditto-trt-t4/*.engine` automatically, skips `ditto_onnx` download/conversion, and finishes setup in ~2–3 minutes.

---

## 4. Starting the Backend & Local Frontend

### On Kaggle (Cloud GPU Backend)
```bash
%%bash
cd /kaggle/working/ditto-talkinghead
bash app/cloud/start_server.sh
```
`start_server.sh` starts Uvicorn (`127.0.0.1:8000`) with `app/cloud/env_vars.sh` (`CUDA_VISIBLE_DEVICES=0,1`), waits for `/health` (`sdk_ready: true`), starts `cloudflared` (with automatic `429` retry), and prints:
- `CLOUD BACKEND URL : https://<random>.trycloudflare.com`
- `OPEN LOCAL UI     : http://127.0.0.1:8080/?backend=https://<random>.trycloudflare.com`

### On Your Local Windows PC
Run the launcher with the printed tunnel URL (or run without arguments and paste the URL in the top bar):
```powershell
.\app\cloud\launch_local.ps1 -BackendUrl "https://<random>.trycloudflare.com"
```
You can also open the `DIRECT REMOTE UI` URL (`https://<random>.trycloudflare.com`) directly in any browser without running a local static server.

---

## 5. Free-Tier AI & Voice Providers

By default everything works with **zero API keys**:
- **STT**: `browser` (Web Speech API in Chrome/Edge, ₹0)
- **LLM**: `fallback` (built-in offline conversational responder, ₹0)
- **TTS**: `edge` (Microsoft Edge-TTS neural voices, ₹0)

To enable generative AI answers and Whisper cloud STT, set environment variables or Kaggle Secrets before starting `start_server.sh` (see `app/cloud/.env.example`):
- `GROQ_API_KEY` (Groq Llama 3.3 + Whisper — free tier available)
- `GEMINI_API_KEY` (Google Gemini — free tier available)
- `OPENAI_API_KEY` / `DEEPGRAM_API_KEY` (optional BYOK)

---

## 6. Repository Layout (`app/` & `docs/`)

```text
app/
├── requirements-server.txt        # Cloud GPU Python server packages
├── client/                        # Responsive zero-build frontend UI
│   ├── index.html
│   ├── styles.css
│   └── app.js                     # DV binary decoder, AVSyncPlayer, STT, theme
├── server/                        # FastAPI + WebSocket + optimized Ditto runtime
│   ├── main.py                    # REST + /ws/avatar endpoints + static serving
│   ├── session_manager.py         # Binary packing, frame/PCM16 lockstep alignment
│   ├── streaming_sdk.py           # RealtimeStreamSDK, FastPutBack, FastDecodeF3D
│   ├── trt_optimizer.py           # FastTRTProxy (zero-realloc, CUDA streams, DMA)
│   ├── audio_buffer.py            # (3,5,2) streaming chunker & resampling
│   ├── tts_service.py             # Edge-TTS streaming PCM16 synthesis
│   ├── ai_pipeline.py             # STT -> LLM streaming -> sentence TTS
│   ├── benchmark.py               # Stage-level GPU & FPS profiler
│   └── test_ws_client.py          # Automated REST + WS end-to-end test client
└── cloud/                         # Kaggle setup, TRT conversion, and launchers
    ├── .env.example
    ├── setup_kaggle.sh
    ├── start_server.sh
    ├── launch_local.ps1
    ├── convert_trt_kaggle.py
    ├── verify_env.py
    ├── verify_trt_kaggle.py
    └── package_for_kaggle.py
docs/
└── ARCHITECTURE_AND_SETUP.md
```
