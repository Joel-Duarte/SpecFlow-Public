from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
import numpy as np
import websockets


def default_nemo_speech_bin() -> str:
    return (
        os.environ.get("NEMO_SPEECH_BIN")
        or shutil.which("nemo-speech")
        or str(Path.home() / ".local" / "bin" / "nemo-speech")
    )


class NemotronAsrServer:
    def __init__(self, port: int = 18088, binary: str | None = None) -> None:
        self.port = port
        self.binary = binary or default_nemo_speech_bin()
        self._proc: subprocess.Popen[str] | None = None

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/audio/transcriptions/realtime"

    @property
    def http_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/audio/transcriptions"

    async def start(self) -> None:
        self._proc = subprocess.Popen(
            [self.binary, "serve", "--asr-model", "nemotron-3.5", "--port", str(self.port), "--no-ui"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        async with httpx.AsyncClient(timeout=1.0) as client:
            for _ in range(40):
                try:
                    r = await client.get(f"http://127.0.0.1:{self.port}/health")
                    if r.status_code == 200:
                        return
                except Exception:
                    pass
                await asyncio.sleep(0.2)
        raise RuntimeError("nemo-speech serve failed to become healthy")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
        self._proc = None


class NemotronStreamingSession:
    def __init__(
        self,
        ws_url: str,
        on_partial: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self.ws_url = ws_url
        self.on_partial = on_partial
        self._ws: Any = None
        self._reader_task: asyncio.Task[None] | None = None
        self._text_acc: list[str] = []
        self.partials: list[str] = []
        self.last_text = ""
        self._callback_tasks: list[asyncio.Task[Any]] = []
        self._completed_event = asyncio.Event()

    async def start(self) -> None:
        self._ws = await websockets.connect(self.ws_url)
        await asyncio.wait_for(self._ws.recv(), timeout=2.0)
        self._reader_task = asyncio.create_task(self._reader())

    async def _reader(self) -> None:
        assert self._ws is not None
        try:
            while True:
                try:
                    raw = await asyncio.wait_for(self._ws.recv(), timeout=2.0)
                except (asyncio.TimeoutError, websockets.ConnectionClosed):
                    break
                msg = json.loads(raw)
                mtype = msg.get("type", "")
                if mtype == "conversation.item.input_audio_transcription.delta":
                    d = msg.get("delta", "")
                    if d:
                        self._text_acc.append(d)
                        joined = "".join(self._text_acc).strip()
                        if joined and joined != self.last_text:
                            self.last_text = joined
                            self.partials.append(joined)
                            if self.on_partial is not None:
                                self._callback_tasks.append(asyncio.create_task(self.on_partial(joined)))
                elif mtype == "conversation.item.input_audio_transcription.completed":
                    tr = (msg.get("transcript") or "").strip()
                    if tr:
                        self.last_text = tr
                    break
        finally:
            self._completed_event.set()

    async def send_pcm16(self, pcm16: bytes) -> None:
        if self._ws is not None and pcm16:
            await self._ws.send(pcm16)

    async def finalize(self) -> tuple[str, list[str], float]:
        if self._ws is None:
            return "", list(self.partials), 0.0
        t0 = time.perf_counter()
        silence = b"\x00" * (16000 * 2 * 320 // 1000)
        try:
            await self._ws.send(silence)
            try:
                await asyncio.wait_for(self._completed_event.wait(), timeout=0.22)
            except asyncio.TimeoutError:
                pass
            await self._ws.close()
        except Exception:
            pass
        if self._reader_task is not None:
            try:
                await self._reader_task
            except Exception:
                pass
        if self._callback_tasks:
            pending = [t for t in self._callback_tasks if not t.done()]
            if pending:
                await asyncio.wait(pending, timeout=0.05)
        fin_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self.last_text.strip(), list(self.partials), fin_ms

    async def abort(self) -> None:
        for t in self._callback_tasks:
            if not t.done():
                t.cancel()
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
        self._ws = None


async def transcribe_nemotron_streaming(
    ws_url: str,
    samples_f32: np.ndarray,
    *,
    pace_ms: float = 20.0,
) -> tuple[str, list[str], float]:
    sess = NemotronStreamingSession(ws_url)
    await sess.start()
    pcm16 = (np.clip(samples_f32, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    for i in range(0, len(pcm16), 640):
        await sess.send_pcm16(pcm16[i : i + 640])
        if pace_ms > 0:
            await asyncio.sleep(pace_ms / 1000.0)
    return await sess.finalize()


def compute_revision_stability(partials: list[str], final_text: str) -> dict[str, Any]:
    seq = [p.strip() for p in partials if p.strip()]
    if final_text.strip() and (not seq or seq[-1] != final_text.strip()):
        seq.append(final_text.strip())
    if len(seq) <= 1:
        return {"transitions": 0, "rewrites": 0, "non_monotonic_rate": 0.0}
    rewrites = 0
    for prev, cur in zip(seq, seq[1:]):
        if not cur.lower().startswith(prev.lower()):
            rewrites += 1
    transitions = len(seq) - 1
    return {
        "transitions": transitions,
        "rewrites": rewrites,
        "non_monotonic_rate": round(rewrites / transitions, 4),
    }
