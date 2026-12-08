from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from specflow_lab.config import default_paths, load_manifest
from specflow_lab.llm_manager import (
    GpuVramInfo,
    LlamaServerManager,
    select_llm_model,
)
from specflow_lab.sidecar_client import (
    McpHttpClient,
    MockAdminClient,
    SidecarRpcError,
    SpecflowSidecarClient,
    make_auth_context,
    make_transcript_delta,
)
from specflow_lab.speech import (
    DEFAULT_KOKORO_MODEL,
    DEFAULT_VITS_MODEL,
    StreamingSttEngine,
    TtsSynthesizer,
    word_error_rate,
)


def test_llm_vram_tier_selection() -> None:
    sel_7b = select_llm_model(
        device="auto",
        vram_info=GpuVramInfo(total_mib=12288, used_mib=2000, free_mib=10288),
    )
    assert sel_7b.spec.preset == "qwen2.5-7b-instruct-q4_k_m"
    assert sel_7b.use_gpu is True
    assert sel_7b.n_gpu_layers > 0

    sel_3b = select_llm_model(
        device="auto",
        vram_info=GpuVramInfo(total_mib=12288, used_mib=7800, free_mib=4200),
    )
    assert sel_3b.spec.preset == "qwen2.5-3b-instruct-q4_k_m"
    assert sel_3b.use_gpu is True

    sel_15b = select_llm_model(
        device="auto",
        vram_info=GpuVramInfo(total_mib=12288, used_mib=9800, free_mib=2200),
    )
    assert sel_15b.spec.preset == "qwen2.5-1.5b-instruct-q4_k_m"
    assert sel_15b.use_gpu is True

    sel_low = select_llm_model(
        device="auto",
        vram_info=GpuVramInfo(total_mib=12288, used_mib=11200, free_mib=900),
    )
    assert sel_low.spec.preset == "qwen2.5-1.5b-instruct-q4_k_m"
    assert sel_low.use_gpu is False
    assert sel_low.n_gpu_layers == 0

    sel_cpu = select_llm_model(
        device="cpu",
        vram_info=GpuVramInfo(total_mib=12288, used_mib=1000, free_mib=11000),
    )
    assert sel_cpu.use_gpu is False
    assert sel_cpu.n_gpu_layers == 0


def test_sherpa_vits_kokoro_and_streaming_stt() -> None:
    stt = StreamingSttEngine(num_threads=2)
    vits = TtsSynthesizer(DEFAULT_VITS_MODEL, num_threads=4)
    kokoro = TtsSynthesizer(DEFAULT_KOKORO_MODEL, num_threads=4)

    phrase = "Please check my calendar and tell me the weather in Portland."

    vits_res = vits.synthesize(phrase, sid=0, speed=1.0)
    assert vits_res.samples.size > 0
    assert np.isfinite(vits_res.samples).all()
    assert vits_res.sample_rate > 0
    assert vits_res.duration_ms > 500.0
    assert vits_res.ttfa_ms > 0.0
    assert vits_res.rtf > 0.0

    kokoro_res = kokoro.synthesize(phrase, sid=2, speed=1.0)
    assert kokoro.num_speakers >= 10
    assert kokoro_res.samples.size > 0
    assert np.isfinite(kokoro_res.samples).all()
    assert kokoro_res.sample_rate == 24000
    assert kokoro_res.duration_ms > 500.0

    for res in (vits_res, kokoro_res):
        transcript, updates = stt.transcribe_streaming(
            res.samples, res.sample_rate, chunk_ms=20
        )
        partials = [u for u in updates if not u.is_final]
        assert len(partials) >= 1, "streaming 20ms ingestion must emit partial transcripts"
        assert any(u.is_final for u in updates)
        wer = word_error_rate(phrase, transcript)
        assert wer <= 0.35, f"unexpectedly high round-trip WER {wer:.2f}: {transcript!r}"

    manifest = load_manifest(default_paths().manifest_path)
    models = manifest.get("models", {})
    assert f"stt:{stt.model_spec.name}" in models
    assert f"tts:{vits.model_spec.name}" in models
    assert f"tts:{kokoro.model_spec.name}" in models


def test_llama_server_health_and_tool_call_smoke() -> None:
    mgr = LlamaServerManager()
    with mgr as endpoint:
        assert endpoint.managed is True
        assert endpoint.base_url.startswith("http://127.0.0.1:")
        result = mgr.verify_tool_call()
        assert result["tool_name"] == "weather_forecast"
        assert "location" in result["arguments"]
        assert "portland" in str(result["arguments"]["location"]).lower()
    assert mgr.endpoint is None


async def _start_mock_sidecar_server(expected_token: str, unix_path: Path | None = None):
    received: list[dict[str, Any]] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                frame = json.loads(line.decode("utf-8"))
                tok = str(frame.get("token", "")).removeprefix("Bearer ").strip()
                if tok != expected_token:
                    resp = {"ok": False, "error": "unauthorized"}
                else:
                    received.append(frame)
                    op = frame.get("op", "ingest")
                    resp = {"ok": True, "op": op, "data": {"accepted": True}}
                writer.write((json.dumps(resp) + "\n").encode("utf-8"))
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    if unix_path is not None:
        server = await asyncio.start_unix_server(handle, path=str(unix_path))
        return server, None, received
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, port, received


@pytest.mark.asyncio
async def test_sidecar_client_tcp_and_unix_all_ops(tmp_path: Path) -> None:
    token = "test-secret-token"
    server, port, received = await _start_mock_sidecar_server(token)
    auth = make_auth_context()
    try:
        async with SpecflowSidecarClient(auth_token="wrong-token", port=port) as bad_client:
            with pytest.raises(SidecarRpcError, match="unauthorized"):
                await bad_client.stats()

        async with SpecflowSidecarClient(auth_token=token, port=port) as client:
            ev = make_transcript_delta(session="s1", turn=1, revision=1, text="weather in porto")
            assert (await client.ingest(ev))["ok"] is True
            assert (
                await client.before_response(
                    session="s1",
                    turn=1,
                    revision=1,
                    final_text="weather in porto",
                    auth_context=auth,
                )
            )["op"] == "before_response"
            assert (await client.sync_l2(upstream="mock", force=True))["op"] == "sync_l2"
            assert (
                await client.authorize_commit(
                    action_id="act-1",
                    plan_hash="abc123",
                    principal="lab-user",
                    auth_context=auth,
                )
            )["op"] == "authorize_commit"
            assert (
                await client.oracle_hint(
                    session="s1",
                    turn=1,
                    tool="weather.forecast",
                    args={"location": "Porto"},
                    auth_context=auth,
                )
            )["op"] == "oracle_hint"
            assert (await client.stats())["op"] == "stats"
            assert (await client.reset_session("s1"))["op"] == "reset_session"
        assert [r["op"] for r in received] == [
            "ingest",
            "before_response",
            "sync_l2",
            "authorize_commit",
            "oracle_hint",
            "stats",
            "reset_session",
        ]
    finally:
        server.close()
        await server.wait_closed()

    sock_path = tmp_path / "sidecar.sock"
    u_server, _, u_received = await _start_mock_sidecar_server(token, unix_path=sock_path)
    try:
        async with SpecflowSidecarClient(auth_token=token, unix_path=sock_path) as u_client:
            res = await u_client.stats()
            assert res["ok"] is True
        assert len(u_received) == 1
    finally:
        u_server.close()
        await u_server.wait_closed()


@pytest.mark.asyncio
async def test_mcp_http_and_mock_admin_clients() -> None:
    admin_log: list[tuple[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/admin/state":
                body = json.dumps({"version": 2, "emails": []}).encode("utf-8")
            elif self.path == "/admin/audit":
                body = json.dumps([{"seq": 1, "tool": "weather.forecast"}]).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))

            if self.path == "/mcp":
                method = payload.get("method")
                req_id = payload.get("id")
                if method == "notifications/initialized":
                    self.send_response(202)
                    self.end_headers()
                    return
                if method == "initialize":
                    rpc_resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}},
                    }
                    sse = f"event: message\ndata: {json.dumps(rpc_resp)}\n\n".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Mcp-Session-Id", "sess-42")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                assert self.headers.get("Mcp-Session-Id") == "sess-42"
                if method == "tools/list":
                    result = {"tools": [{"name": "weather.forecast", "description": "Weather"}]}
                elif method == "tools/call":
                    result = {
                        "content": [{"type": "text", "text": "17C"}],
                        "structuredContent": {"location": payload["params"]["arguments"]["location"]},
                    }
                else:
                    result = {}
                body = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path in ("/admin/reset", "/admin/faults", "/admin/mutate"):
                admin_log.append((self.path, payload))
                body = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        async with McpHttpClient(f"http://127.0.0.1:{port}/mcp") as mcp:
            tools = await mcp.list_tools()
            assert [t["name"] for t in tools] == ["weather.forecast"]
            call_res = await mcp.call_tool("weather.forecast", {"location": "Porto"})
            assert call_res["structuredContent"]["location"] == "Porto"

        async with MockAdminClient(f"http://127.0.0.1:{port}") as admin:
            assert (await admin.reset(scenario_id="scn-1", seed=42))["ok"] is True
            assert (await admin.set_faults({"latency_profile": "normal"}))["ok"] is True
            assert (await admin.mutate({"bump_version": True}))["ok"] is True
            state = await admin.get_state()
            assert state["version"] == 2
            audit = await admin.get_audit()
            assert len(audit) == 1
        assert [p for p, _ in admin_log] == ["/admin/reset", "/admin/faults", "/admin/mutate"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_llama_server_manager_custom_model_and_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from specflow_lab import llm_manager

    model_file = tmp_path / "Custom-9B-Q4_K_M.gguf"
    model_file.write_bytes(b"\x00" * 1024)
    mmproj_file = tmp_path / "mmproj-Custom.gguf"
    mmproj_file.write_bytes(b"\x00" * 512)
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    captured: dict[str, Any] = {}

    def fake_probe() -> llm_manager.GpuVramInfo:
        return llm_manager.GpuVramInfo(total_mib=12288, used_mib=1000, free_mib=11288)

    def fake_spawn(self, **kwargs: Any) -> llm_manager.LlmEndpoint:
        captured["kwargs"] = kwargs
        return llm_manager.LlmEndpoint(
            base_url="http://127.0.0.1:18080/v1",
            model_id=kwargs["preset"],
            managed=True,
            use_gpu=kwargs["use_gpu"],
            preset=kwargs["preset"],
            binary_path=kwargs["binary_path"],
            model_path=kwargs["gguf_path"],
        )

    monkeypatch.setattr(llm_manager, "probe_gpu_vram", fake_probe)
    monkeypatch.setattr(llm_manager.LlamaServerManager, "_spawn_and_wait", fake_spawn)

    mgr = llm_manager.LlamaServerManager(
        llama_server_bin=fake_bin,
        model_path=model_file,
        model_alias="qwen3.5-9b",
        mmproj_path=mmproj_file,
        reasoning="off",
        reasoning_budget=0,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        parallel=2,
        extra_args=["--temp", "0"],
    )
    ep = mgr.start()
    assert ep.model_id == "qwen3.5-9b"
    assert ep.use_gpu is True
    assert captured["kwargs"]["n_gpu_layers"] == 99
    assert mgr.reasoning == "off"
    assert mgr.cache_type_k == "q8_0"
    assert mgr.mmproj_path == mmproj_file
