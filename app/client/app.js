(() => {
  "use strict";

  const MAGIC_0 = 0x44; // 'D'
  const MAGIC_1 = 0x56; // 'V'
  const HEADER_BYTES = 20;
  const MSG_AV_FRAME = 1;
  const MSG_IDLE_FRAME = 2;
  const AUDIO_SR = 16000;

  const SYNC_PRESETS = {
    low: { startFrames: 6, rebufferFrames: 10, waitTurn: false },
    auto: { startFrames: 18, rebufferFrames: 22, waitTurn: false },
    smooth: { startFrames: 180, rebufferFrames: 90, waitTurn: true },
  };
  const LS_API_KEY = "ditto_session_api_key";

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  const els = {
    connectForm: $("connectForm"),
    backendUrlInput: $("backendUrlInput"),
    connectBtn: $("connectBtn"),
    connPill: $("connPill"),
    connText: $("connText"),
    gpuText: $("gpuText"),
    themeToggle: $("themeToggle"),
    themeIconSun: $("themeIconSun"),
    themeIconMoon: $("themeIconMoon"),

    stageCard: $("stageCard"),
    avatarStateText: $("avatarStateText"),
    resPill: $("resPill"),
    fpsVal: $("fpsVal"),
    ttffVal: $("ttffVal"),
    bufVal: $("bufVal"),
    rttVal: $("rttVal"),
    avatarCanvas: $("avatarCanvas"),
    stagePlaceholder: $("stagePlaceholder"),

    convToggleBtn: $("convToggleBtn"),
    convToggleLabel: $("convToggleLabel"),
    stopBtn: $("stopBtn"),
    muteBtn: $("muteBtn"),
    muteIconOff: $("muteIconOff"),
    muteIconOn: $("muteIconOn"),
    muteLabel: $("muteLabel"),
    qualityPreset: $("qualityPreset"),
    syncModeSelect: $("syncModeSelect"),

    clearChatBtn: $("clearChatBtn"),
    chatLog: $("chatLog"),
    liveSpeechPreview: $("liveSpeechPreview"),
    liveSpeechText: $("liveSpeechText"),
    chatForm: $("chatForm"),
    chatInput: $("chatInput"),
    micBtn: $("micBtn"),
    micBtnLabel: $("micBtnLabel"),
    ttsOnlyBtn: $("ttsOnlyBtn"),
    sendChatBtn: $("sendChatBtn"),

    avatarSelect: $("avatarSelect"),
    avatarPreviewImg: $("avatarPreviewImg"),
    avatarUploadInput: $("avatarUploadInput"),
    audioSelect: $("audioSelect"),
    playAudioBtn: $("playAudioBtn"),
    audioUploadInput: $("audioUploadInput"),

    sttSelect: $("sttSelect"),
    sttHint: $("sttHint"),
    llmSelect: $("llmSelect"),
    apiKeyInput: $("apiKeyInput"),
    voiceSelect: $("voiceSelect"),
    kbUploadInput: $("kbUploadInput"),
    kbStatusBox: $("kbStatusBox"),
    kbTitleInput: $("kbTitleInput"),
    kbTextInput: $("kbTextInput"),
    kbAddTextBtn: $("kbAddTextBtn"),
    kbClearBtn: $("kbClearBtn"),
    jpegQualityRange: $("jpegQualityRange"),
    jpegQualityVal: $("jpegQualityVal"),
    toastStack: $("toastStack"),
  };

  const ctx2d = els.avatarCanvas.getContext("2d", { alpha: false });

  // App state
  const state = {
    httpBase: "",
    ws: null,
    connected: false,
    conversationMode: false,
    micActive: false,
    avatarState: "idle",
    muted: false,
    assistantStreamingEl: null,
    lastPingSentMs: 0,
    pingTimer: null,
    lastConfigSent: null,
    idleHoldBitmap: null,
    idleLoopFrames: [],
    idleLoopKey: "",
    idleLoopStartMs: 0,
    serverProviders: null,
  };

  // -------------------------
  // Theme & Tabs & Toasts
  // -------------------------
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("ditto_theme", theme);
    const isLight = theme === "light";
    els.themeIconSun.classList.toggle("hidden", isLight);
    els.themeIconMoon.classList.toggle("hidden", !isLight);
  }

  applyTheme(localStorage.getItem("ditto_theme") || "dark");
  els.themeToggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  function showToast(message, kind = "info", durationMs = 4000) {
    const el = document.createElement("div");
    el.className = `toast ${kind === "error" ? "toast-error" : kind === "success" ? "toast-success" : ""}`;
    el.textContent = message;
    els.toastStack.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, durationMs);
  }

  // -------------------------
  // URL Helpers
  // -------------------------
  function normalizeHttpBase(raw) {
    let url = (raw || "").trim().replace(/\/+$/, "");
    if (!url) return "";
    if (url.startsWith("wss://")) url = "https://" + url.slice(6);
    else if (url.startsWith("ws://")) url = "http://" + url.slice(5);
    else if (!/^https?:\/\//i.test(url)) url = "https://" + url;
    return url;
  }

  function httpToWsUrl(httpBase) {
    if (httpBase.startsWith("https://")) return "wss://" + httpBase.slice(8) + "/ws/avatar";
    return "ws://" + httpBase.slice(7) + "/ws/avatar";
  }

  function resolveInitialBackendUrl() {
    const params = new URLSearchParams(window.location.search);
    const fromQuery = params.get("backend");
    if (fromQuery) return normalizeHttpBase(fromQuery);

    const saved = localStorage.getItem("ditto_backend_url");
    if (saved) return normalizeHttpBase(saved);

    const staticPorts = new Set(["8080", "5500", "5173", "3000"]);
    if (staticPorts.has(window.location.port)) {
      return "http://127.0.0.1:8000";
    }
    if (window.location.protocol.startsWith("http")) {
      return window.location.origin;
    }
    return "http://127.0.0.1:8000";
  }

  // -------------------------
  // Synchronized A/V Player (Continuous AudioWorklet Ring Buffer)
  // -------------------------
  const PLAYER_WORKLET_CODE = `
    class StreamPcmPlayer extends AudioWorkletProcessor {
      constructor() {
        super();
        this.inRate = 16000;
        this.ring = new Float32Array(16000 * 120);
        this.writeIdx = 0;
        this.readPos = 0.0;
        this.playing = false;
        this.turnEnded = false;
        this.fadeGain = 0.0;
        this.gen = 0;
        this._ticks = 0;
        this.port.onmessage = (e) => {
          const msg = e.data;
          if (msg.type === "push") {
            const chunk = msg.samples;
            const len = this.ring.length;
            for (let i = 0; i < chunk.length; i++) {
              this.ring[this.writeIdx % len] = chunk[i];
              this.writeIdx++;
            }
          } else if (msg.type === "play") {
            this.playing = true;
          } else if (msg.type === "turn_ended") {
            this.turnEnded = Boolean(msg.ended);
          } else if (msg.type === "reset") {
            this.gen = msg.gen || 0;
            this.writeIdx = 0;
            this.readPos = 0.0;
            this.playing = false;
            this.turnEnded = false;
            this.fadeGain = 0.0;
          }
        };
      }
      process(inputs, outputs) {
        const out = outputs[0][0];
        if (!this.playing) {
          out.fill(0);
          return true;
        }
        const len = this.ring.length;
        const step = this.inRate / sampleRate;
        for (let i = 0; i < out.length; i++) {
          const idx0 = Math.floor(this.readPos);
          if (idx0 + 1 >= this.writeIdx) {
            out.fill(0, i);
            this.playing = false;
            this.fadeGain = 0.0;
            this.port.postMessage({ type: "underrun", gen: this.gen, readPos: this.readPos, avail: 0 });
            return true;
          }
          const frac = this.readPos - idx0;
          const s0 = this.ring[idx0 % len];
          const s1 = this.ring[(idx0 + 1) % len];
          if (this.fadeGain < 1.0) this.fadeGain = Math.min(1.0, this.fadeGain + 0.02);
          out[i] = (s0 + (s1 - s0) * frac) * this.fadeGain;
          this.readPos += step;
        }
        this._ticks++;
        if (this._ticks % 4 === 0) {
          this.port.postMessage({
            type: "progress",
            gen: this.gen,
            readPos: this.readPos,
            avail: Math.max(0, this.writeIdx - this.readPos),
          });
        }
        return true;
      }
    }
    registerProcessor("stream-pcm-player", StreamPcmPlayer);
  `;

  class AVSyncPlayer {
    constructor(canvas, ctx) {
      this.canvas = canvas;
      this.ctx = ctx;
      this.audioCtx = null;
      this.gainNode = null;
      this.workletNode = null;
      this.workletReady = false;
      this._workletPromise = null;
      this.workletPlaying = false;
      this.workletAvailSamples = 0;
      this.reportedReadPos = 0;
      this.reportedAtMs = 0;

      this.incoming = [];
      this.scheduledVideo = [];
      this.activeSources = new Set();
      this.nextAudioTime = 0;
      this.useFallback = false;
      this.turnEnded = false;
      this.hasStartedBurst = false;
      this.onIdleCallback = null;
      this._rafId = null;
      this._drawGeneration = 0;
      this._audioGen = 0;
      this._lastIdleFrameIdx = -1;
      this.autoBonusFrames = 0;
      this.lastStreamFps = 19.5;
      this.turnTextChars = 0;
      this.pendingSegments = [];
      this.activeSegIdx = 0;
      this.hasExplicitSegments = false;
      this.serverTurnDone = false;
      this._startRaf();
    }

    setTurnText(text) {
      if (!this.hasExplicitSegments) {
        this.turnTextChars = (text || "").trim().length;
      }
    }

    setMeasuredFps(fps) {
      if (typeof fps === "number" && fps >= 8 && fps <= 60) {
        this.lastStreamFps = fps;
      }
    }

    startSegment(segmentIdx, text) {
      this.hasExplicitSegments = true;
      const textChars = (text || "").trim().length;
      const isInitialSlot =
        segmentIdx === this.activeSegIdx &&
        !this.hasStartedBurst &&
        this.incoming.length === 0 &&
        this.scheduledVideo.length === 0 &&
        !this.workletPlaying &&
        !this.turnEnded &&
        this.pendingSegments.length === 0;
      if (isInitialSlot) {
        this.turnTextChars = textChars;
        return;
      }
      this.pendingSegments.push({ segmentIdx, textChars, packets: [], ended: false });
      this._maybeAdvanceOrIdle();
    }

    markSegmentEnded(segmentIdx) {
      if (this.pendingSegments.length > 0) {
        const target =
          this.pendingSegments.find((s) => s.segmentIdx === segmentIdx) ||
          this.pendingSegments[this.pendingSegments.length - 1];
        target.ended = true;
        return;
      }
      this._markActiveEnded();
    }

    _markActiveEnded() {
      this.turnEnded = true;
      if (this.workletNode) {
        this.workletNode.port.postMessage({ type: "turn_ended", ended: true });
      }
      this._drain();
      this._maybeAdvanceOrIdle();
    }

    _getEffectiveStartFrames(preset, isAuto, bonus) {
      if (!isAuto) return preset.startFrames;
      const genFps = Math.max(10, Math.min(35, this.lastStreamFps || 19.5));
      if (genFps >= 25.0) {
        return Math.max(8, Math.min(24, 8 + Math.floor(bonus / 2)));
      }
      const estFrames = this.turnTextChars > 0 ? Math.max(40, Math.round(this.turnTextChars * 1.6)) : 160;
      const deficit = Math.ceil(estFrames * (1.0 - genFps / 25.0)) + 4;
      return Math.max(10, Math.min(110, deficit + Math.floor(bonus / 2)));
    }

    ensureAudio() {
      if (!this.audioCtx) {
        const AudioCtor = window.AudioContext || window.webkitAudioContext;
        this.audioCtx = new AudioCtor({ latencyHint: "interactive" });
        this.gainNode = this.audioCtx.createGain();
        this.gainNode.gain.value = state.muted ? 0 : 1;
        this.gainNode.connect(this.audioCtx.destination);
      }
      if (this.audioCtx.state === "suspended") {
        this.audioCtx.resume().catch(() => {});
      }
      if (!this._workletPromise && !this.useFallback) {
        if (!this.audioCtx.audioWorklet) {
          this.useFallback = true;
          return;
        }
        const blobUrl = URL.createObjectURL(new Blob([PLAYER_WORKLET_CODE], { type: "application/javascript" }));
        this._workletPromise = this.audioCtx.audioWorklet
          .addModule(blobUrl)
          .then(() => {
            URL.revokeObjectURL(blobUrl);
            this.workletNode = new AudioWorkletNode(this.audioCtx, "stream-pcm-player", {
              numberOfInputs: 0,
              numberOfOutputs: 1,
              outputChannelCount: [1],
            });
            this.workletNode.port.onmessage = (ev) => {
              const m = ev.data;
              if ((m.gen || 0) !== this._audioGen) return;
              if (m.type === "progress") {
                this.reportedReadPos = m.readPos;
                this.reportedAtMs = performance.now();
                this.workletAvailSamples = m.avail;
              } else if (m.type === "underrun") {
                this.workletPlaying = false;
                this.workletAvailSamples = 0;
                this.reportedReadPos = m.readPos;
                this.reportedAtMs = performance.now();
                if (!this.turnEnded && (!els.syncModeSelect.value || els.syncModeSelect.value === "auto")) {
                  this.autoBonusFrames = Math.min(36, (this.autoBonusFrames || 0) + 10);
                }
                this._drain();
                this._maybeNotifyIdle();
              }
            };
            this.workletNode.port.postMessage({ type: "reset", gen: this._audioGen });
            this.workletNode.connect(this.gainNode);
            this.workletReady = true;
            this._drain();
          })
          .catch((err) => {
            URL.revokeObjectURL(blobUrl);
            console.warn("AudioWorklet unavailable, falling back to AudioBufferSource:", err);
            this.useFallback = true;
            this._drain();
          });
      }
    }

    setMuted(muted) {
      if (this.gainNode && this.audioCtx) {
        this.gainNode.gain.setTargetAtTime(muted ? 0 : 1, this.audioCtx.currentTime, 0.015);
      }
    }

    _getPreset() {
      return SYNC_PRESETS[els.syncModeSelect.value] || SYNC_PRESETS.auto;
    }

    drawBitmap(bmp) {
      if (!bmp) return;
      if (this.canvas.width !== bmp.width || this.canvas.height !== bmp.height) {
        this.canvas.width = bmp.width;
        this.canvas.height = bmp.height;
      }
      els.resPill.textContent = `${bmp.width}×${bmp.height}`;
      els.stagePlaceholder.classList.add("hidden");
      this.ctx.drawImage(bmp, 0, 0, this.canvas.width, this.canvas.height);
    }

    showIdleFrame(jpegBytes) {
      const gen = this._drawGeneration;
      const blob = new Blob([jpegBytes], { type: "image/jpeg" });
      createImageBitmap(blob)
        .then((bmp) => {
          if (gen !== this._drawGeneration) {
            bmp.close();
            return;
          }
          if (
            !this.workletPlaying &&
            this.activeSources.size === 0 &&
            this.scheduledVideo.length === 0 &&
            state.idleLoopFrames.length <= 1
          ) {
            this.drawBitmap(bmp);
          }
          if (state.idleHoldBitmap) state.idleHoldBitmap.close();
          state.idleHoldBitmap = bmp;
        })
        .catch(() => {});
    }

    enqueueAVFrame(frameIdx, mediaTsMs, jpegBuffer, pcmFloat32) {
      this.ensureAudio();
      const blob = new Blob([jpegBuffer], { type: "image/jpeg" });
      const pkt = { frameIdx, mediaTsMs, bmp: null, broken: false, cancelled: false, pcmFloat32 };
      createImageBitmap(blob)
        .then((bmp) => {
          if (pkt.cancelled) {
            bmp.close();
            return;
          }
          pkt.bmp = bmp;
        })
        .catch(() => {
          pkt.broken = true;
        });
      if (this.pendingSegments.length > 0) {
        this.pendingSegments[this.pendingSegments.length - 1].packets.push(pkt);
      } else {
        this.incoming.push(pkt);
        this._drain();
      }
    }

    markTurnEnded() {
      this.serverTurnDone = true;
      if (this.pendingSegments.length === 0) {
        this._markActiveEnded();
      } else {
        this.pendingSegments[this.pendingSegments.length - 1].ended = true;
        this._maybeAdvanceOrIdle();
      }
    }

    _drain() {
      if (!this.audioCtx) return;
      if (!this.useFallback && !this.workletReady) return;

      const preset = this._getPreset();
      const isAuto = !els.syncModeSelect.value || els.syncModeSelect.value === "auto";
      const bonus = isAuto ? (this.autoBonusFrames || 0) : 0;
      if (!this.turnEnded) {
        if (preset.waitTurn) {
          return;
        }
        const startNeeded = this._getEffectiveStartFrames(preset, isAuto, bonus);
        if (!this.hasStartedBurst && this.incoming.length < startNeeded) {
          return;
        }
        const totalAvailFrames = this.incoming.length + Math.floor(this.workletAvailSamples / 640);
        if (this.hasStartedBurst && !this.workletPlaying && !this.useFallback && totalAvailFrames < preset.rebufferFrames + Math.floor(bonus / 2)) {
          return;
        }
      }

      if (this.incoming.length === 0) return;
      this.hasStartedBurst = true;

      if (!this.useFallback && this.workletReady) {
        let totalSamples = 0;
        for (const pkt of this.incoming) totalSamples += pkt.pcmFloat32.length;
        const merged = new Float32Array(totalSamples);
        let offset = 0;
        while (this.incoming.length > 0) {
          const pkt = this.incoming.shift();
          merged.set(pkt.pcmFloat32, offset);
          offset += pkt.pcmFloat32.length;
          this.scheduledVideo.push(pkt);
        }
        if (merged.length > 0) {
          this.workletAvailSamples += merged.length;
          this.workletNode.port.postMessage({ type: "push", samples: merged }, [merged.buffer]);
          if (!this.workletPlaying) {
            this.workletPlaying = true;
            this.reportedAtMs = performance.now();
            this.workletNode.port.postMessage({ type: "play" });
          }
        }
        return;
      }

      // Stitched AudioBufferSource fallback (single merged node per burst avoids 40ms boundary clicks)
      const now = this.audioCtx.currentTime;
      if (this.nextAudioTime < now + 0.025) {
        this.nextAudioTime = now + 0.03;
      }
      let totalSamples = 0;
      for (const pkt of this.incoming) totalSamples += pkt.pcmFloat32.length;
      const merged = new Float32Array(totalSamples);
      const burstStart = this.nextAudioTime;
      let offset = 0;
      while (this.incoming.length > 0) {
        const pkt = this.incoming.shift();
        const dur = pkt.pcmFloat32.length > 0 ? pkt.pcmFloat32.length / AUDIO_SR : 0.04;
        const t0 = burstStart + offset / AUDIO_SR;
        merged.set(pkt.pcmFloat32, offset);
        offset += pkt.pcmFloat32.length;
        pkt.startTime = t0;
        this.scheduledVideo.push(pkt);
        this.nextAudioTime = t0 + dur;
      }
      if (merged.length > 0) {
        const buf = this.audioCtx.createBuffer(1, merged.length, AUDIO_SR);
        buf.copyToChannel(merged, 0);
        const src = this.audioCtx.createBufferSource();
        src.buffer = buf;
        src.connect(this.gainNode);
        this.activeSources.add(src);
        src.onended = () => {
          this.activeSources.delete(src);
          this._maybeNotifyIdle();
        };
        src.start(burstStart);
      }
    }

    _maybeAdvanceOrIdle() {
      const audioActive = this.useFallback ? this.activeSources.size > 0 : this.workletPlaying;
      if (
        !this.turnEnded ||
        this.incoming.length > 0 ||
        audioActive ||
        this.scheduledVideo.length > 0
      ) {
        return;
      }

      if (this.pendingSegments.length > 0) {
        const nextSeg = this.pendingSegments.shift();
        this._audioGen += 1;
        if (this.workletNode) {
          this.workletNode.port.postMessage({ type: "reset", gen: this._audioGen });
        }
        this.workletPlaying = false;
        this.workletAvailSamples = 0;
        this.reportedReadPos = 0;
        this.reportedAtMs = 0;
        for (const src of this.activeSources) {
          try {
            src.onended = null;
            src.stop();
          } catch (_) {}
        }
        this.activeSources.clear();
        this.nextAudioTime = 0;
        this.activeSegIdx = nextSeg.segmentIdx;
        this.incoming = nextSeg.packets;
        this.turnEnded = nextSeg.ended;
        if (this.turnEnded && this.workletNode) {
          this.workletNode.port.postMessage({ type: "turn_ended", ended: true });
        }
        this.hasStartedBurst = false;
        this.turnTextChars = nextSeg.textChars;
        this._drain();
        if (this.turnEnded && this.incoming.length === 0) {
          this._maybeAdvanceOrIdle();
        }
        return;
      }

      if (this.serverTurnDone && typeof this.onIdleCallback === "function") {
        const cb = this.onIdleCallback;
        this.onIdleCallback = null;
        cb();
      }
    }

    _maybeNotifyIdle() {
      this._maybeAdvanceOrIdle();
    }

    reset() {
      this._drawGeneration += 1;
      this._audioGen += 1;
      if (this.workletNode) {
        this.workletNode.port.postMessage({ type: "reset", gen: this._audioGen });
      }
      this.workletPlaying = false;
      this.workletAvailSamples = 0;
      this.reportedReadPos = 0;
      this.reportedAtMs = 0;

      for (const src of this.activeSources) {
        try {
          src.onended = null;
          src.stop();
        } catch (_) {}
      }
      this.activeSources.clear();

      for (const item of this.incoming) {
        item.cancelled = true;
        if (item.bmp) {
          item.bmp.close();
          item.bmp = null;
        }
      }
      for (const item of this.scheduledVideo) {
        item.cancelled = true;
        if (item.bmp) {
          item.bmp.close();
          item.bmp = null;
        }
      }
      for (const seg of this.pendingSegments) {
        for (const item of seg.packets) {
          item.cancelled = true;
          if (item.bmp) {
            item.bmp.close();
            item.bmp = null;
          }
        }
      }
      this.pendingSegments = [];
      this.activeSegIdx = 0;
      this.hasExplicitSegments = false;
      this.serverTurnDone = false;
      this.incoming = [];
      this.scheduledVideo = [];
      this.nextAudioTime = 0;
      this.turnEnded = false;
      this.hasStartedBurst = false;
      this.turnTextChars = 0;
      this.onIdleCallback = null;
      this._lastIdleFrameIdx = -1;
      els.bufVal.textContent = "0 ms";
      if (state.idleHoldBitmap && state.idleLoopFrames.length <= 1) {
        this.drawBitmap(state.idleHoldBitmap);
      }
    }

    _startRaf() {
      const tick = () => {
        if (this.audioCtx) {
          if (this.incoming.length > 0) {
            this._drain();
          }

          if (!this.useFallback) {
            const availMs = Math.round((this.workletAvailSamples / AUDIO_SR) * 1000);
            const prebufMs = this.incoming.length * 40;
            els.bufVal.textContent = `${availMs + prebufMs} ms`;

            const interpMs = this.workletPlaying
              ? Math.min(35, Math.max(0, performance.now() - this.reportedAtMs))
              : 0;
            const curMediaMs = (this.reportedReadPos / AUDIO_SR) * 1000 + interpMs;

            let latestDue = null;
            const forceFlush = this.turnEnded && this.incoming.length === 0 && !this.workletPlaying;
            while (
              this.scheduledVideo.length > 0 &&
              (this.scheduledVideo[0].bmp || this.scheduledVideo[0].broken) &&
              (forceFlush || this.scheduledVideo[0].mediaTsMs <= curMediaMs + 12)
            ) {
              const item = this.scheduledVideo.shift();
              if (latestDue && latestDue.bmp) {
                latestDue.bmp.close();
                latestDue.bmp = null;
              }
              latestDue = item;
            }
            if (latestDue && latestDue.bmp) {
              this.drawBitmap(latestDue.bmp);
              latestDue.bmp.close();
              latestDue.bmp = null;
            }
          } else {
            const now = this.audioCtx.currentTime;
            const queuedAudioMs = Math.max(0, Math.round((this.nextAudioTime - now) * 1000));
            const prebufMs = this.incoming.length * 40;
            els.bufVal.textContent = `${queuedAudioMs + prebufMs} ms`;

            let latestDue = null;
            while (
              this.scheduledVideo.length > 0 &&
              (this.scheduledVideo[0].bmp || this.scheduledVideo[0].broken) &&
              this.scheduledVideo[0].startTime <= now + 0.01
            ) {
              const item = this.scheduledVideo.shift();
              if (latestDue && latestDue.bmp) {
                latestDue.bmp.close();
                latestDue.bmp = null;
              }
              latestDue = item;
            }
            if (latestDue && latestDue.bmp) {
              this.drawBitmap(latestDue.bmp);
              latestDue.bmp.close();
              latestDue.bmp = null;
            }
          }

          if (this.scheduledVideo.length === 0 && this.turnEnded) {
            this._maybeNotifyIdle();
          }
        }

        const isIdleVisual =
          !this.workletPlaying &&
          this.activeSources.size === 0 &&
          this.scheduledVideo.length === 0 &&
          this.incoming.length === 0 &&
          this.pendingSegments.length === 0 &&
          state.avatarState !== "speaking";
        if (isIdleVisual && state.idleLoopFrames.length > 1) {
          if (!state.idleLoopStartMs) {
            state.idleLoopStartMs = performance.now();
          }
          const idx =
            Math.floor((performance.now() - state.idleLoopStartMs) / (1000 / 24)) %
            state.idleLoopFrames.length;
          if (idx !== this._lastIdleFrameIdx) {
            this._lastIdleFrameIdx = idx;
            this.drawBitmap(state.idleLoopFrames[idx]);
          }
        } else {
          this._lastIdleFrameIdx = -1;
          state.idleLoopStartMs = 0;
        }
        this._rafId = requestAnimationFrame(tick);
      };
      this._rafId = requestAnimationFrame(tick);
    }
  }

  const player = new AVSyncPlayer(els.avatarCanvas, ctx2d);

  // -------------------------
  // WebSocket & REST Client
  // -------------------------
  function setConnectionStatus(mode, label) {
    state.connected = mode === "connected";
    els.connPill.className = `pill pill-${mode}`;
    els.connText.textContent = label;
    els.connectBtn.textContent = state.connected ? "Reconnect" : "Connect";

    const disabled = !state.connected;
    els.convToggleBtn.disabled = disabled;
    els.stopBtn.disabled = disabled;
    els.micBtn.disabled = disabled;
    els.ttsOnlyBtn.disabled = disabled;
    els.sendChatBtn.disabled = disabled;
    els.playAudioBtn.disabled = disabled;
    if (els.kbAddTextBtn) els.kbAddTextBtn.disabled = disabled;
  }

  function setAvatarState(nextState) {
    state.avatarState = nextState || "idle";
    els.stageCard.classList.remove("state-idle", "state-listening", "state-thinking", "state-speaking");
    els.stageCard.classList.add(`state-${state.avatarState}`);
    const labels = {
      idle: "Idle",
      listening: "Listening",
      thinking: "Thinking",
      speaking: "Speaking",
    };
    els.avatarStateText.textContent = labels[state.avatarState] || state.avatarState;
  }

  function getSelectedQuality() {
    const [maxStr, stepsStr] = (els.qualityPreset.value || "512:4").split(":");
    return {
      max_size: Number(maxStr) || 512,
      sampling_timesteps: Number(stepsStr) || 4,
      jpeg_quality: Number(els.jpegQualityRange.value) || 70,
    };
  }

  function buildCommonPayload() {
    const q = getSelectedQuality();
    const apiKey = els.apiKeyInput ? els.apiKeyInput.value.trim() : "";
    const payload = {
      avatar: els.avatarSelect.value || "custom_character.jpg",
      max_size: q.max_size,
      sampling_timesteps: q.sampling_timesteps,
      jpeg_quality: q.jpeg_quality,
      llm_provider: els.llmSelect.value || "fallback",
      tts_provider: "edge",
      voice: els.voiceSelect.value || "en-US-JennyNeural",
      stt_provider: els.sttSelect.value || "local",
    };
    if (apiKey) {
      payload.api_key = apiKey;
    }
    return payload;
  }

  function sendWsJson(obj) {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
      showToast("Not connected to cloud backend.", "error");
      return false;
    }
    state.ws.send(JSON.stringify(obj));
    return true;
  }

  function sendInitConfig() {
    if (!state.connected) return;
    const payload = buildCommonPayload();
    sendWsJson({ type: "init", ...payload });
    updateAvatarPreviewThumb();
    loadIdleLoop(payload.avatar, payload.max_size);
  }

  function updateAvatarPreviewThumb() {
    const name = els.avatarSelect.value;
    if (!state.httpBase || !name) return;
    els.avatarPreviewImg.src = `${state.httpBase}/api/avatar/preview?name=${encodeURIComponent(name)}&max_size=512`;
  }

  async function loadIdleLoop(avatarName, maxSize) {
    if (!state.httpBase || !avatarName) return;
    const key = `${state.httpBase}|${avatarName}|${maxSize}`;
    if (state.idleLoopKey === key && state.idleLoopFrames.length > 1) return;
    state.idleLoopKey = key;
    try {
      const resp = await fetch(
        `${state.httpBase}/api/avatar/idle_loop?name=${encodeURIComponent(avatarName)}&max_size=${maxSize}`
      );
      if (!resp.ok) return;
      const buf = await resp.arrayBuffer();
      if (state.idleLoopKey !== key || buf.byteLength < 8) return;
      const view = new DataView(buf);
      const count = view.getUint32(0, false);
      let offset = 4;
      const bitmapPromises = [];
      for (let i = 0; i < count && offset + 4 <= buf.byteLength; i++) {
        const len = view.getUint32(offset, false);
        offset += 4;
        if (offset + len > buf.byteLength) break;
        const blob = new Blob([buf.slice(offset, offset + len)], { type: "image/jpeg" });
        offset += len;
        bitmapPromises.push(createImageBitmap(blob));
      }
      const bitmaps = await Promise.all(bitmapPromises);
      if (state.idleLoopKey !== key) {
        for (const bmp of bitmaps) bmp.close();
        return;
      }
      for (const oldBmp of state.idleLoopFrames) oldBmp.close();
      state.idleLoopFrames = bitmaps;
      state.idleLoopStartMs = performance.now();
    } catch (_) {}
  }

  function detectKeyProvider(apiKey) {
    const k = (apiKey || "").trim();
    if (!k) return null;
    if (k.startsWith("AIza")) return "gemini";
    if (k.startsWith("gsk_")) return "groq";
    if (k.startsWith("sk-")) return "openai";
    return "any";
  }

  function renderLlmOptions(autoSelectFromKey = false) {
    const prov = state.serverProviders;
    if (!prov) return;
    const key = els.apiKeyInput ? els.apiKeyInput.value.trim() : "";
    const detected = detectKeyProvider(key);
    const prevValue = els.llmSelect.value;

    els.llmSelect.innerHTML = "";
    for (const p of prov.llm_providers || []) {
      const byokEnabled =
        detected === "any"
          ? ["gemini", "groq", "openai"].includes(p.id)
          : detected === p.id;
      const usable = Boolean(p.configured || byokEnabled);
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = usable
        ? byokEnabled && !p.configured
          ? `${p.label} (session key)`
          : p.label
        : `${p.label} (no key)`;
      opt.disabled = !usable;
      els.llmSelect.appendChild(opt);
    }

    if (
      autoSelectFromKey &&
      detected &&
      detected !== "any" &&
      (prevValue === "fallback" || !prevValue)
    ) {
      els.llmSelect.value = detected;
    } else if ([...els.llmSelect.options].some((o) => o.value === prevValue && !o.disabled)) {
      els.llmSelect.value = prevValue;
    } else if (prov.llm_default) {
      els.llmSelect.value = prov.llm_default;
    }
  }

  async function refreshKbStatus() {
    if (!state.httpBase || !els.kbStatusBox) return;
    try {
      const resp = await fetch(`${state.httpBase}/api/kb`);
      if (!resp.ok) return;
      const kb = await resp.json();
      const sourceNames = (kb.sources || []).map((s) =>
        typeof s === "string" ? s : `${s.name} (${s.chunks})`
      );
      const srcPreview = sourceNames.slice(0, 4).join(" · ");
      const extra = sourceNames.length > 4 ? ` +${sourceNames.length - 4} more` : "";
      els.kbStatusBox.innerHTML =
        `<strong>${kb.total_chunks || 0} chunks active</strong> ` +
        `(${kb.builtin_chunks || 0} built-in · ${kb.custom_chunks || 0} custom)<br>` +
        `<span class="hint">${srcPreview}${extra}</span>`;
    } catch (_) {}
  }

  async function loadMetadata() {
    const [healthRes, avRes, audRes, provRes] = await Promise.all([
      fetch(`${state.httpBase}/health`),
      fetch(`${state.httpBase}/api/avatars`),
      fetch(`${state.httpBase}/api/audios`),
      fetch(`${state.httpBase}/api/providers`),
    ]);

    if (!healthRes.ok) throw new Error(`Health check failed (${healthRes.status})`);
    const health = await healthRes.json();
    updateGpuTelemetry(health);

    const avData = await avRes.json();
    const avList = avData.avatars || [];
    const prevAvatar = els.avatarSelect.value || (
      avList.some((a) => a.name === "custom_character.jpg")
        ? "custom_character.jpg"
        : (health.default_avatar || "custom_character.jpg")
    );
    els.avatarSelect.innerHTML = "";
    for (const item of avList) {
      const opt = document.createElement("option");
      opt.value = item.name;
      opt.textContent = item.source === "uploaded" ? `${item.name} (uploaded)` : item.name;
      els.avatarSelect.appendChild(opt);
    }
    if ([...els.avatarSelect.options].some((o) => o.value === prevAvatar)) {
      els.avatarSelect.value = prevAvatar;
    }
    updateAvatarPreviewThumb();
    const q = getSelectedQuality();
    loadIdleLoop(els.avatarSelect.value || "custom_character.jpg", q.max_size);

    const audData = await audRes.json();
    els.audioSelect.innerHTML = "";
    for (const item of audData.audios || []) {
      const opt = document.createElement("option");
      opt.value = item.name;
      opt.textContent = item.source === "uploaded" ? `${item.name} (uploaded)` : item.name;
      els.audioSelect.appendChild(opt);
    }

    const prov = await provRes.json();
    state.serverProviders = prov;
    renderLlmOptions(true);
    refreshKbStatus();

    els.sttSelect.innerHTML = "";
    for (const p of prov.stt_providers || []) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.configured ? p.label : `${p.label} (no key)`;
      opt.disabled = !p.configured;
      els.sttSelect.appendChild(opt);
    }
    if (prov.stt_default) els.sttSelect.value = prov.stt_default;

    els.voiceSelect.innerHTML = "";
    for (const v of prov.voices || []) {
      const opt = document.createElement("option");
      opt.value = v.id;
      opt.textContent = v.label;
      els.voiceSelect.appendChild(opt);
    }
    if (prov.default_voice) els.voiceSelect.value = prov.default_voice;
  }

  function updateGpuTelemetry(msg) {
    if (!msg) return;
    if (msg.gpu_available === false) {
      els.gpuText.textContent = "CPU Mode";
      return;
    }
    if (msg.gpu_name) {
      const used = msg.vram_used_mb != null ? `${Math.round(msg.vram_used_mb)}` : "—";
      const total = msg.vram_total_mb != null ? `${Math.round(msg.vram_total_mb)}` : "—";
      els.gpuText.textContent = `${msg.gpu_name} · ${used}/${total} MB`;
    }
  }

  function handleBinaryMessage(arrayBuffer) {
    if (arrayBuffer.byteLength < HEADER_BYTES) return;
    const view = new DataView(arrayBuffer);
    if (view.getUint8(0) !== MAGIC_0 || view.getUint8(1) !== MAGIC_1) return;

    const msgType = view.getUint8(2);
    const frameIdx = view.getUint32(4, false);
    const mediaTsMs = view.getUint32(8, false);
    const jpegLen = view.getUint32(12, false);
    const pcmLen = view.getUint32(16, false);

    if (HEADER_BYTES + jpegLen + pcmLen > arrayBuffer.byteLength) return;

    const jpegBytes = arrayBuffer.slice(HEADER_BYTES, HEADER_BYTES + jpegLen);

    if (msgType === MSG_IDLE_FRAME) {
      player.showIdleFrame(jpegBytes);
      return;
    }

    if (msgType === MSG_AV_FRAME) {
      const sampleCount = Math.floor(pcmLen / 2);
      const pcmFloat32 = new Float32Array(sampleCount);
      const pcmOffset = HEADER_BYTES + jpegLen;
      for (let i = 0; i < sampleCount; i++) {
        pcmFloat32[i] = view.getInt16(pcmOffset + i * 2, true) / 32768.0;
      }
      player.enqueueAVFrame(frameIdx, mediaTsMs, jpegBytes, pcmFloat32);
    }
  }

  // -------------------------
  // Chat Transcript Helpers
  // -------------------------
  function clearEmptyPlaceholder() {
    const empty = els.chatLog.querySelector(".chat-empty");
    if (empty) empty.remove();
  }

  function appendChatBubble(role, text) {
    clearEmptyPlaceholder();
    const div = document.createElement("div");
    div.className = `msg msg-${role}`;
    div.textContent = text;
    els.chatLog.appendChild(div);
    els.chatLog.scrollTop = els.chatLog.scrollHeight;
    return div;
  }

  function handleJsonMessage(msg) {
    switch (msg.type) {
      case "status": {
        const prev = state.avatarState;
        const next = msg.state || "idle";
        setAvatarState(next);
        updateGpuTelemetry(msg);
        if ((next === "thinking" || (next === "speaking" && prev !== "thinking")) && prev !== next) {
          player.reset();
        }
        break;
      }

      case "telemetry":
        if (msg.fps != null && msg.fps > 0) {
          els.fpsVal.textContent = msg.fps.toFixed(1);
          player.setMeasuredFps(msg.fps);
        }
        if (msg.ttff_ms != null && msg.ttff_ms > 0) els.ttffVal.textContent = `${Math.round(msg.ttff_ms)} ms`;
        updateGpuTelemetry(msg);
        break;

      case "pong":
        if (state.lastPingSentMs > 0) {
          els.rttVal.textContent = `${Math.round(performance.now() - state.lastPingSentMs)} ms`;
        }
        updateGpuTelemetry(msg);
        break;

      case "transcript":
        if (msg.role === "assistant") {
          player.setTurnText(msg.text);
          if (state.assistantStreamingEl) {
            state.assistantStreamingEl.textContent = msg.text;
            state.assistantStreamingEl = null;
          } else {
            appendChatBubble("assistant", msg.text);
          }
        } else if (msg.role === "user") {
          appendChatBubble("user", msg.text);
        }
        els.chatLog.scrollTop = els.chatLog.scrollHeight;
        break;

      case "llm_delta":
        if (!state.assistantStreamingEl) {
          state.assistantStreamingEl = appendChatBubble("assistant", msg.delta || "");
        } else {
          state.assistantStreamingEl.textContent += msg.delta || "";
          els.chatLog.scrollTop = els.chatLog.scrollHeight;
        }
        player.setTurnText(state.assistantStreamingEl.textContent);
        break;

      case "segment_start":
        player.startSegment(msg.segment || 0, msg.text || "");
        break;

      case "segment_done":
        player.markSegmentEnded(msg.segment || 0);
        break;

      case "turn_done":
        if (msg.fps != null && msg.fps > 0) els.fpsVal.textContent = msg.fps.toFixed(1);
        if (msg.ttff_ms != null && msg.ttff_ms > 0) els.ttffVal.textContent = `${Math.round(msg.ttff_ms)} ms`;
        player.onIdleCallback = () => {
          if (state.conversationMode && state.connected && !state.micActive && !msg.cancelled) {
            startVoiceInput().catch((err) => showToast(err.message, "error"));
          }
        };
        player.markTurnEnded();
        break;

      case "history_cleared":
        state.assistantStreamingEl = null;
        els.chatLog.innerHTML = '<div class="chat-empty">Conversation cleared. Say hello to start a new thread.</div>';
        break;

      case "error":
        showToast(msg.message || "Server error", "error");
        state.assistantStreamingEl = null;
        break;
    }
  }

  async function connectBackend(rawUrl) {
    const httpBase = normalizeHttpBase(rawUrl);
    if (!httpBase) {
      showToast("Enter a valid backend URL.", "error");
      return;
    }

    if (state.ws) {
      try { state.ws.close(); } catch (_) {}
      state.ws = null;
    }
    if (state.pingTimer) {
      clearInterval(state.pingTimer);
      state.pingTimer = null;
    }

    state.httpBase = httpBase;
    localStorage.setItem("ditto_backend_url", httpBase);
    els.backendUrlInput.value = httpBase;
    setConnectionStatus("connecting", "Connecting…");

    try {
      await loadMetadata();
    } catch (err) {
      setConnectionStatus("disconnected", "Unreachable");
      showToast(`Backend check failed: ${err.message}`, "error");
      return;
    }

    const wsUrl = httpToWsUrl(httpBase);
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.onopen = () => {
      setConnectionStatus("connected", "Connected");
      showToast("Connected to remote Ditto GPU backend", "success", 2500);
      sendInitConfig();
      state.pingTimer = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          state.lastPingSentMs = performance.now();
          ws.send(JSON.stringify({ type: "ping" }));
        }
      }, 10000);
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        try {
          handleJsonMessage(JSON.parse(ev.data));
        } catch (err) {
          console.error("Invalid JSON frame", err);
        }
      } else if (ev.data instanceof ArrayBuffer) {
        handleBinaryMessage(ev.data);
      }
    };

    ws.onerror = () => {
      showToast("WebSocket transport error", "error");
    };

    ws.onclose = () => {
      setConnectionStatus("disconnected", "Disconnected");
      setAvatarState("idle");
      stopVoiceInput(true);
      if (state.pingTimer) {
        clearInterval(state.pingTimer);
        state.pingTimer = null;
      }
    };
  }

  // -------------------------
  // Microphone / STT Capture
  // -------------------------
  let speechRec = null;
  let micStream = null;
  let micCtx = null;
  let micNode = null;
  let micCleanup = null;

  function downsampleTo16kPcm16(floatSamples, inRate) {
    const outRate = AUDIO_SR;
    if (inRate === outRate) {
      const pcm = new Int16Array(floatSamples.length);
      for (let i = 0; i < floatSamples.length; i++) {
        const s = Math.max(-1, Math.min(1, floatSamples[i]));
        pcm[i] = s < 0 ? s * 32768 : s * 32767;
      }
      return pcm.buffer;
    }
    const ratio = inRate / outRate;
    const outLen = Math.floor(floatSamples.length / ratio);
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const idx = Math.floor(i * ratio);
      const s = Math.max(-1, Math.min(1, floatSamples[idx]));
      pcm[i] = s < 0 ? s * 32768 : s * 32767;
    }
    return pcm.buffer;
  }

  async function startVoiceInput() {
    if (!state.connected || state.micActive) return;
    player.ensureAudio();

    // Barge-in if avatar is currently speaking
    if (state.avatarState === "speaking" || state.avatarState === "thinking") {
      interruptTurn();
    }

    const sttMode = els.sttSelect.value || "local";
    if (sttMode === "browser") {
      const Rec = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!Rec) {
        if ([...els.sttSelect.options].some((o) => o.value === "local" && !o.disabled)) {
          els.sttSelect.value = "local";
          showToast("Browser SpeechRecognition unavailable — switched to Server Whisper mic.", "info", 3500);
          return startVoiceInput();
        }
        showToast("Browser SpeechRecognition unavailable here.", "error", 5000);
        state.conversationMode = false;
        syncConvButton();
        return;
      }

      const rec = new Rec();
      speechRec = rec;
      rec.lang = "en-US";
      rec.interimResults = true;
      rec.continuous = false;

      let finalTranscript = "";
      let fallbackNeeded = false;
      state.micActive = true;
      syncMicUi("Listening…");
      setAvatarState("listening");

      rec.onresult = (event) => {
        let interim = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const chunk = event.results[i][0].transcript;
          if (event.results[i].isFinal) finalTranscript += chunk + " ";
          else interim += chunk;
        }
        const preview = (finalTranscript + interim).trim();
        els.liveSpeechText.textContent = preview || "Listening…";
      };

      rec.onerror = (event) => {
        if (event.error === "network" || event.error === "service-not-allowed") {
          if ([...els.sttSelect.options].some((o) => o.value === "local" && !o.disabled)) {
            fallbackNeeded = true;
            els.sttSelect.value = "local";
            showToast("Browser STT hit network error — switched to Server Whisper mic!", "info", 4000);
            return;
          }
        }
        if (event.error !== "aborted" && event.error !== "no-speech") {
          showToast(`Speech error: ${event.error}`, "error");
        }
      };

      rec.onend = () => {
        const text = finalTranscript.trim();
        speechRec = null;
        state.micActive = false;
        syncMicUi();
        if (fallbackNeeded && state.connected) {
          startVoiceInput().catch((err) => showToast(err.message, "error"));
          return;
        }
        if (text && state.connected) {
          sendChatTurn(text);
        } else if (state.avatarState === "listening") {
          setAvatarState("idle");
          if (state.conversationMode && state.connected) {
            setTimeout(() => {
              if (state.conversationMode && !state.micActive && state.avatarState === "idle") {
                startVoiceInput().catch(() => {});
              }
            }, 350);
          }
        }
      };

      try {
        rec.start();
      } catch (err) {
        speechRec = null;
        state.micActive = false;
        syncMicUi();
        setAvatarState("idle");
        showToast(`Mic error: ${err.message}`, "error");
      }
      return;
    }

    // Server STT mode (PCM16 streaming over WebSocket with silence auto-send VAD)
    try {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (err) {
      state.conversationMode = false;
      syncConvButton();
      setAvatarState("idle");
      throw new Error(`Microphone access denied/unavailable: ${err.message}`);
    }
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    micCtx = new AudioCtor();
    const source = micCtx.createMediaStreamSource(micStream);

    state.micActive = true;
    setAvatarState("listening");
    syncMicUi("Listening… speak naturally (auto-sends on pause, or click Stop Mic)");
    sendWsJson({ type: "mic_start", sample_rate: AUDIO_SR });

    const workletCode = `
      class PcmCaptureProcessor extends AudioWorkletProcessor {
        process(inputs) {
          const ch = inputs[0] && inputs[0][0];
          if (ch) this.port.postMessage(ch.slice());
          return true;
        }
      }
      registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
    `;
    const blobUrl = URL.createObjectURL(new Blob([workletCode], { type: "application/javascript" }));
    await micCtx.audioWorklet.addModule(blobUrl);
    URL.revokeObjectURL(blobUrl);

    micNode = new AudioWorkletNode(micCtx, "pcm-capture-processor");
    let heardSpeech = false;
    let lastVoiceTs = performance.now();
    const listenStartTs = performance.now();
    micNode.port.onmessage = (ev) => {
      if (!state.micActive || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
      const samples = ev.data;
      let sumSq = 0;
      for (let i = 0; i < samples.length; i++) {
        sumSq += samples[i] * samples[i];
      }
      const rms = Math.sqrt(sumSq / Math.max(1, samples.length));
      const now = performance.now();
      if (rms > 0.012) {
        if (!heardSpeech) {
          heardSpeech = true;
          els.liveSpeechText.textContent = "Heard voice… keep speaking or pause to send";
        }
        lastVoiceTs = now;
      }

      const pcmBuf = downsampleTo16kPcm16(samples, micCtx.sampleRate);
      state.ws.send(pcmBuf);

      if (heardSpeech && now - lastVoiceTs > 1300) {
        stopVoiceInput(false);
      } else if (!heardSpeech && state.conversationMode && now - listenStartTs > 10000) {
        stopVoiceInput(true);
        state.conversationMode = false;
        syncConvButton();
        setAvatarState("idle");
      }
    };
    const silentSink = micCtx.createGain();
    silentSink.gain.value = 0;
    source.connect(micNode);
    micNode.connect(silentSink);
    silentSink.connect(micCtx.destination);
    micCleanup = () => {
      try { source.disconnect(); } catch (_) {}
      try { micNode.disconnect(); } catch (_) {}
      try { silentSink.disconnect(); } catch (_) {}
      micStream.getTracks().forEach((t) => t.stop());
      micCtx.close().catch(() => {});
      micStream = null;
      micCtx = null;
      micNode = null;
    };
  }

  function stopVoiceInput(abortOnly = false) {
    if (!state.micActive) return;
    state.micActive = false;
    syncMicUi();

    if (speechRec) {
      try {
        if (abortOnly) speechRec.abort();
        else speechRec.stop();
      } catch (_) {}
      speechRec = null;
      return;
    }

    if (micCleanup) {
      micCleanup();
      micCleanup = null;
    }
    if (!abortOnly && state.connected) {
      sendWsJson({ type: "mic_end", ...buildCommonPayload() });
    } else if (abortOnly && state.connected) {
      sendWsJson({ type: "stop" });
    }
  }

  function syncMicUi(liveText = "") {
    els.micBtn.classList.toggle("recording", state.micActive);
    els.micBtnLabel.textContent = state.micActive ? "Stop Mic" : "Speak";
    els.liveSpeechPreview.classList.toggle("hidden", !state.micActive);
    if (liveText) els.liveSpeechText.textContent = liveText;
  }

  function syncConvButton() {
    els.convToggleBtn.classList.toggle("active-conv", state.conversationMode);
    els.convToggleLabel.textContent = state.conversationMode ? "End Conversation" : "Start Conversation";
  }

  // -------------------------
  // User Actions
  // -------------------------
  function interruptTurn() {
    player.reset();
    state.assistantStreamingEl = null;
    sendWsJson({ type: "stop" });
  }

  function sendChatTurn(text) {
    const clean = (text || "").trim();
    if (!clean) return;
    player.ensureAudio();
    player.reset();
    state.assistantStreamingEl = null;
    sendWsJson({ type: "chat_text", text: clean, ...buildCommonPayload() });
  }

  function sendTtsTurn(text) {
    const clean = (text || "").trim();
    if (!clean) return;
    player.ensureAudio();
    player.reset();
    state.assistantStreamingEl = null;
    sendWsJson({ type: "tts_speak", text: clean, ...buildCommonPayload() });
  }

  els.connectForm.addEventListener("submit", (e) => {
    e.preventDefault();
    connectBackend(els.backendUrlInput.value);
  });

  els.convToggleBtn.addEventListener("click", () => {
    state.conversationMode = !state.conversationMode;
    syncConvButton();
    if (state.conversationMode) {
      startVoiceInput().catch((err) => {
        showToast(err.message, "error");
        state.conversationMode = false;
        syncConvButton();
      });
    } else {
      stopVoiceInput(true);
      interruptTurn();
    }
  });

  els.stopBtn.addEventListener("click", () => {
    state.conversationMode = false;
    syncConvButton();
    stopVoiceInput(true);
    interruptTurn();
  });

  els.muteBtn.addEventListener("click", () => {
    state.muted = !state.muted;
    player.setMuted(state.muted);
    els.muteIconOff.classList.toggle("hidden", state.muted);
    els.muteIconOn.classList.toggle("hidden", !state.muted);
    els.muteLabel.textContent = state.muted ? "Muted" : "Audio On";
  });

  els.micBtn.addEventListener("click", () => {
    if (state.micActive) {
      stopVoiceInput(false);
    } else {
      startVoiceInput().catch((err) => showToast(err.message, "error"));
    }
  });

  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = els.chatInput.value.trim();
    if (!text) return;
    els.chatInput.value = "";
    sendChatTurn(text);
  });

  els.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      els.chatForm.requestSubmit();
    }
  });

  els.ttsOnlyBtn.addEventListener("click", () => {
    const text = els.chatInput.value.trim();
    if (!text) {
      showToast("Type text first to synthesize with TTS.", "error");
      return;
    }
    els.chatInput.value = "";
    sendTtsTurn(text);
  });

  els.clearChatBtn.addEventListener("click", () => {
    sendWsJson({ type: "clear_history" });
  });

  els.playAudioBtn.addEventListener("click", () => {
    const audioName = els.audioSelect.value;
    if (!audioName) return;
    player.ensureAudio();
    player.reset();
    sendWsJson({ type: "play_audio", audio: audioName, ...buildCommonPayload() });
  });

  els.avatarSelect.addEventListener("change", sendInitConfig);
  els.qualityPreset.addEventListener("change", () => {
    player.autoBonusFrames = 0;
    sendInitConfig();
  });
  els.syncModeSelect.addEventListener("change", () => {
    player.autoBonusFrames = 0;
  });
  els.jpegQualityRange.addEventListener("input", () => {
    els.jpegQualityVal.textContent = els.jpegQualityRange.value;
  });
  els.jpegQualityRange.addEventListener("change", sendInitConfig);

  async function uploadAsset(file, endpoint, selectEl, onDone) {
    if (!state.httpBase) {
      showToast("Connect to backend before uploading.", "error");
      return;
    }
    const form = new FormData();
    form.append("file", file);
    try {
      const resp = await fetch(`${state.httpBase}${endpoint}`, { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Upload failed");
      await loadMetadata();
      selectEl.value = data.name;
      if (onDone) onDone(data.name);
      showToast(`Uploaded ${data.name}`, "success", 3000);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  els.avatarUploadInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) uploadAsset(file, "/api/upload/avatar", els.avatarSelect, () => sendInitConfig());
    e.target.value = "";
  });

  els.audioUploadInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) uploadAsset(file, "/api/upload/audio", els.audioSelect);
    e.target.value = "";
  });

  if (els.apiKeyInput) {
    try {
      const savedKey = localStorage.getItem(LS_API_KEY) || "";
      if (savedKey) els.apiKeyInput.value = savedKey;
    } catch (_) {}
    els.apiKeyInput.addEventListener("input", () => {
      try {
        const val = els.apiKeyInput.value.trim();
        if (val) localStorage.setItem(LS_API_KEY, val);
        else localStorage.removeItem(LS_API_KEY);
      } catch (_) {}
      renderLlmOptions(true);
    });
  }

  if (els.kbUploadInput) {
    els.kbUploadInput.addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!file) return;
      if (!state.httpBase) {
        showToast("Connect to backend before uploading KB files.", "error");
        return;
      }
      const form = new FormData();
      form.append("file", file);
      try {
        const resp = await fetch(`${state.httpBase}/api/kb/upload`, { method: "POST", body: form });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "KB upload failed");
        refreshKbStatus();
        showToast(`Indexed ${data.added_chunks || 0} chunks from ${file.name}`, "success", 3200);
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  }

  if (els.kbAddTextBtn) {
    els.kbAddTextBtn.addEventListener("click", async () => {
      if (!state.httpBase) {
        showToast("Connect to backend before adding notes.", "error");
        return;
      }
      const title = (els.kbTitleInput.value || "").trim() || "Custom Note";
      const text = (els.kbTextInput.value || "").trim();
      if (!text) {
        showToast("Enter note text first.", "error");
        return;
      }
      try {
        const resp = await fetch(`${state.httpBase}/api/kb/text`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title, text }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "Failed to add KB note");
        els.kbTitleInput.value = "";
        els.kbTextInput.value = "";
        refreshKbStatus();
        showToast(`Added ${data.added_chunks || 0} chunks to Knowledge Base`, "success", 3000);
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  }

  if (els.kbClearBtn) {
    els.kbClearBtn.addEventListener("click", async () => {
      if (!state.httpBase) return;
      try {
        const resp = await fetch(`${state.httpBase}/api/kb/custom`, { method: "DELETE" });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "Clear failed");
        refreshKbStatus();
        showToast(`Cleared ${data.removed_chunks || 0} custom chunks`, "success", 2600);
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  }

  // Boot
  const initialUrl = resolveInitialBackendUrl();
  els.backendUrlInput.value = initialUrl;
  const _params = new URLSearchParams(window.location.search);
  const _isDirectBackendHost =
    window.location.protocol.startsWith("http") &&
    !new Set(["8080", "5500", "5173", "3000"]).has(window.location.port) &&
    !window.location.hostname.endsWith("github.io");
  if (_params.get("backend") || _isDirectBackendHost) {
    connectBackend(initialUrl);
  }
})();
