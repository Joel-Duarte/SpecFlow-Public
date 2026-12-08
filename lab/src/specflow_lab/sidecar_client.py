from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx


class SidecarRpcError(RuntimeError):
    def __init__(self, message: str, response: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.response = response


class McpClientError(RuntimeError):
    def __init__(self, message: str, code: int | None = None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


def sufficient_runtime_evidence(compiled, contracts):
    if not isinstance(compiled, dict) or compiled.get("complete") is not True:
        return []
    items = compiled.get("evidence")
    if not isinstance(items, list) or not items:
        return []
    for item in items:
        contract = contracts.get(item.get("source")) if isinstance(item, dict) else None
        data = item.get("data") if isinstance(item, dict) else None
        if not contract or not isinstance(data, dict):
            return []
        rows = data.get(contract["singleton"])
        if (not isinstance(rows, list) or len(rows) != 1
            or not isinstance(rows[0], dict)
            or any(not isinstance(rows[0].get(field), str) or not rows[0][field].strip()
                   for field in contract["required_fields"])):
            return []
    return items


def now_mono_ns() -> int:
    return time.monotonic_ns()


def make_auth_context(
    *,
    tenant: str = "lab-tenant",
    principal: str = "lab-user",
    scopes: list[str] | None = None,
    policy_epoch: int = 1,
    locale: str = "en-US",
    timezone_name: str = "UTC",
) -> dict[str, Any]:
    return {
        "tenant": tenant,
        "principal": principal,
        "scopes": sorted(set(scopes or ["read:all", "write:email", "write:calendar"])),
        "policy_epoch": policy_epoch,
        "locale": locale,
        "timezone": timezone_name,
    }


def make_turn_ref(session: str, turn: int, revision: int = 1) -> dict[str, Any]:
    return {"session": session, "turn": turn, "revision": revision}


def make_transcript_delta(
    *,
    session: str,
    turn: int,
    revision: int,
    text: str,
    is_final: bool = False,
    stable_prefix_bytes: int | None = None,
    audio_end_sample: int = 0,
    observed_at_ns: int | None = None,
) -> dict[str, Any]:
    raw_bytes = len(text.encode("utf-8"))
    stable = raw_bytes if stable_prefix_bytes is None else min(stable_prefix_bytes, raw_bytes)
    return {
        "type": "transcript_delta",
        "turn": make_turn_ref(session, turn, revision),
        "stable_prefix_bytes": stable,
        "text": text,
        "is_final": is_final,
        "audio_end_sample": audio_end_sample,
        "observed_at": observed_at_ns if observed_at_ns is not None else now_mono_ns(),
    }


def make_assistant_delta(
    *,
    session: str,
    turn: int,
    revision: int,
    text: str,
    is_final: bool = False,
    observed_at_ns: int | None = None,
) -> dict[str, Any]:
    return {
        "type": "assistant_delta",
        "turn": make_turn_ref(session, turn, revision),
        "text": text,
        "is_final": is_final,
        "observed_at": observed_at_ns if observed_at_ns is not None else now_mono_ns(),
    }


def make_turn_ended(
    *,
    session: str,
    turn: int,
    revision: int = 1,
    observed_at_ns: int | None = None,
) -> dict[str, Any]:
    return {
        "type": "turn_ended",
        "turn": make_turn_ref(session, turn, revision),
        "observed_at": observed_at_ns if observed_at_ns is not None else now_mono_ns(),
    }


def make_barge_in(
    *,
    session: str,
    turn: int,
    observed_at_ns: int | None = None,
) -> dict[str, Any]:
    return {
        "type": "barge_in",
        "session": session,
        "turn": turn,
        "observed_at": observed_at_ns if observed_at_ns is not None else now_mono_ns(),
    }


def make_approval(
    *,
    action_id: str,
    plan_hash: str,
    principal: str,
    auth_context: dict[str, Any],
    expires_at: str | None = None,
) -> dict[str, Any]:
    exp = expires_at or (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    return {
        "type": "approval",
        "action_id": action_id,
        "plan_hash": plan_hash,
        "principal": principal,
        "auth_context": auth_context,
        "expires_at": exp,
    }


def make_session_closed(
    *,
    session: str,
    observed_at_ns: int | None = None,
) -> dict[str, Any]:
    return {
        "type": "session_closed",
        "session": session,
        "observed_at": observed_at_ns if observed_at_ns is not None else now_mono_ns(),
    }


class SpecflowSidecarClient:
    def __init__(
        self,
        *,
        auth_token: str,
        unix_path: Path | str | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        if unix_path is None and port is None:
            raise ValueError("either unix_path or port must be specified")
        if not auth_token.strip():
            raise ValueError("auth_token must be non-empty")
        self.auth_token = auth_token.strip()
        self.unix_path = Path(unix_path) if unix_path is not None else None
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._writer is not None:
            return
        if self.unix_path is not None:
            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(self.unix_path)),
                timeout=self.timeout_s,
            )
        else:
            assert self.port is not None
            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port),
                timeout=self.timeout_s,
            )

    async def close(self) -> None:
        writer = self._writer
        self._reader = None
        self._writer = None
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def __aenter__(self) -> SpecflowSidecarClient:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def _send_frame(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            if self._writer is None or self._reader is None:
                await self.connect()
            assert self._writer is not None and self._reader is not None

            frame = {"token": f"Bearer {self.auth_token}", **payload}
            encoded = (json.dumps(frame, separators=(",", ":")) + "\n").encode("utf-8")
            self._writer.write(encoded)
            await asyncio.wait_for(self._writer.drain(), timeout=self.timeout_s)

            raw_line = await asyncio.wait_for(self._reader.readline(), timeout=self.timeout_s)
            if not raw_line:
                await self.close()
                raise SidecarRpcError("sidecar connection closed unexpectedly")

            resp = json.loads(raw_line.decode("utf-8"))
            if not isinstance(resp, dict):
                raise SidecarRpcError(f"unexpected sidecar response type: {type(resp).__name__}")
            if not resp.get("ok", False):
                raise SidecarRpcError(
                    str(resp.get("error") or "sidecar request rejected"),
                    response=resp,
                )
            return resp

    async def ingest(
        self,
        event: dict[str, Any],
        *,
        auth_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "ingest", "event": event}
        if auth_context is not None:
            payload["auth_context"] = auth_context
        return await self._send_frame(payload)

    async def external_candidate_hint(
        self,
        *,
        session: str,
        turn: int,
        tool: str,
        args: dict[str, Any],
        revision: int = 1,
        confidence: float = 0.85,
        source: str = "external",
        auth_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "external_candidate_hint",
            "session": session,
            "turn": turn,
            "revision": revision,
            "tool": tool,
            "args": args,
            "confidence": confidence,
            "source": source,
        }
        if auth_context is not None:
            payload["auth_context"] = auth_context
        return await self._send_frame(payload)

    async def before_response(
        self,
        *,
        session: str,
        turn: int,
        revision: int,
        final_text: str,
        auth_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "before_response",
            "session": session,
            "turn": turn,
            "revision": revision,
            "final_text": final_text,
        }
        if auth_context is not None:
            payload["auth_context"] = auth_context
        return await self._send_frame(payload)

    async def external_candidate_hint(
        self,
        *,
        session: str,
        turn: int,
        tool: str,
        args: dict[str, Any],
        revision: int = 1,
        confidence: float = 0.85,
        source: str = "external",
        auth_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "external_candidate_hint",
            "session": session,
            "turn": turn,
            "revision": revision,
            "tool": tool,
            "args": args,
            "confidence": confidence,
            "source": source,
        }
        if auth_context is not None:
            payload["auth_context"] = auth_context
        return await self._send_frame(payload)

    async def prepared_snapshot(
        self,
        *,
        session: str,
        turn: int,
        revision: int = 1,
        final_text: str | None = None,
        auth_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "prepared_snapshot",
            "session": session,
            "turn": turn,
            "revision": revision,
        }
        if final_text is not None:
            payload["final_text"] = final_text
        if auth_context is not None:
            payload["auth_context"] = auth_context
        return await self._send_frame(payload)

    async def select_prepared(
        self,
        *,
        session: str,
        turn: int,
        revision: int = 1,
        ids: list[str],
        auth_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "select_prepared",
            "session": session,
            "turn": turn,
            "revision": revision,
            "ids": ids,
        }
        if auth_context is not None:
            payload["auth_context"] = auth_context
        return await self._send_frame(payload)

    async def sync_l2(
        self,
        *,
        upstream: str | None = None,
        resource_uri: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "sync_l2", "force": force}
        if upstream is not None:
            payload["upstream"] = upstream
        if resource_uri is not None:
            payload["resource_uri"] = resource_uri
        return await self._send_frame(payload)

    async def prepare_write(
        self,
        *,
        tool: str,
        args: dict[str, Any],
        session: str | None = None,
        human_preview: str | None = None,
        auth_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "prepare_write",
            "tool": tool,
            "args": args,
        }
        if session is not None:
            payload["session"] = session
        if human_preview is not None:
            payload["human_preview"] = human_preview
        if auth_context is not None:
            payload["auth_context"] = auth_context
        return await self._send_frame(payload)

    async def authorize_commit(
        self,
        *,
        action_id: str,
        plan_hash: str,
        principal: str,
        auth_context: dict[str, Any],
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        exp = expires_at or (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
        return await self._send_frame(
            {
                "op": "authorize_commit",
                "action_id": action_id,
                "plan_hash": plan_hash,
                "principal": principal,
                "auth_context": auth_context,
                "expires_at": exp,
            }
        )

    async def oracle_hint(
        self,
        *,
        session: str,
        turn: int,
        tool: str,
        args: dict[str, Any],
        auth_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "oracle_hint",
            "session": session,
            "turn": turn,
            "tool": tool,
            "args": args,
        }
        if auth_context is not None:
            payload["auth_context"] = auth_context
        return await self._send_frame(payload)

    async def stats(self) -> dict[str, Any]:
        return await self._send_frame({"op": "stats"})

    async def trace_read(self, after: int = 0) -> dict[str, Any]:
        return (await self._send_frame({"op": "trace_read", "after": after}))["trace"]

    async def reset_session(self, session: str) -> dict[str, Any]:
        return await self._send_frame({"op": "reset_session", "session": session})


def _parse_mcp_http_body(resp: httpx.Response) -> dict[str, Any]:
    content_type = resp.headers.get("content-type", "").lower()
    if "text/event-stream" in content_type:
        last_obj: dict[str, Any] | None = None
        for raw_line in resp.text.splitlines():
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str:
                continue
            parsed = json.loads(data_str)
            if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                last_obj = parsed
        if last_obj is None:
            raise McpClientError(f"no JSON-RPC payload in SSE stream: {resp.text[:300]!r}")
        return last_obj

    if not resp.text.strip():
        return {}
    data = resp.json()
    if not isinstance(data, dict):
        raise McpClientError(f"unexpected MCP JSON payload: {type(data).__name__}")
    return data


class McpHttpClient:
    def __init__(
        self,
        endpoint_url: str,
        *,
        auth_token: str | None = None,
        timeout_s: float = 30.0,
        client_name: str = "specflow-lab",
        client_version: str = "0.1.0",
    ) -> None:
        self.endpoint_url = endpoint_url
        self.auth_token = auth_token
        self.timeout_s = timeout_s
        self.client_name = client_name
        self.client_version = client_version
        self._session_id: str | None = None
        self._req_id = 0
        self._initialized = False
        self._http = httpx.AsyncClient(timeout=timeout_s)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    async def close(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> McpHttpClient:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def _rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._req_id += 1
        body: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
        }
        if params is not None:
            body["params"] = params

        resp = await self._http.post(self.endpoint_url, headers=self._headers(), json=body)
        resp.raise_for_status()
        sid = resp.headers.get("mcp-session-id") or resp.headers.get("Mcp-Session-Id")
        if sid:
            self._session_id = sid

        payload = _parse_mcp_http_body(resp)
        if "error" in payload and payload["error"] is not None:
            err = payload["error"]
            raise McpClientError(
                str(err.get("message", "MCP JSON-RPC error")),
                code=err.get("code"),
                data=err.get("data"),
            )
        return payload.get("result")

    async def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        resp = await self._http.post(self.endpoint_url, headers=self._headers(), json=body)
        if resp.status_code not in (200, 202, 204):
            resp.raise_for_status()

    async def initialize(self) -> dict[str, Any]:
        result = await self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {
                    "name": self.client_name,
                    "version": self.client_version,
                },
            },
        )
        await self._notify("notifications/initialized")
        self._initialized = True
        return result or {}

    async def _ensure_initialized(self) -> None:
        if not self._initialized:
            await self.initialize()

    async def list_tools(self) -> list[dict[str, Any]]:
        await self._ensure_initialized()
        result = await self._rpc("tools/list", {})
        if isinstance(result, dict):
            return list(result.get("tools", []))
        return []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        turn: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        await self._ensure_initialized()
        params = {"name": name, "arguments": arguments or {}}
        if turn is not None:
            params["_meta"] = {"specflow.dev/turn": turn}
        result = await self._rpc("tools/call", params)
        return result if isinstance(result, dict) else {"result": result}

    async def list_resources(self) -> list[dict[str, Any]]:
        await self._ensure_initialized()
        result = await self._rpc("resources/list", {})
        if isinstance(result, dict):
            return list(result.get("resources", []))
        return []

    async def read_resource(self, uri: str) -> dict[str, Any]:
        await self._ensure_initialized()
        result = await self._rpc("resources/read", {"uri": uri})
        return result if isinstance(result, dict) else {"result": result}


class MockAdminClient:
    def __init__(
        self,
        base_url: str,
        *,
        auth_token: str | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers: dict[str, str] = {}
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        self._http = httpx.AsyncClient(base_url=self.base_url, headers=headers, timeout=timeout_s)

    async def close(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> MockAdminClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def reset(
        self,
        *,
        scenario_id: str,
        seed: int = 42,
        snapshot_name: str | None = None,
        clear_faults: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "scenario_id": scenario_id,
            "seed": seed,
            "clear_faults": clear_faults,
        }
        if snapshot_name is not None:
            body["snapshot_name"] = snapshot_name
        resp = await self._http.post("/admin/reset", json=body)
        resp.raise_for_status()
        return resp.json() if resp.text.strip() else {"ok": True}

    async def set_faults(self, fault_profile: dict[str, Any]) -> dict[str, Any]:
        resp = await self._http.post("/admin/faults", json=fault_profile)
        resp.raise_for_status()
        return resp.json() if resp.text.strip() else {"ok": True}

    async def mutate(self, mutation: dict[str, Any]) -> dict[str, Any]:
        resp = await self._http.post("/admin/mutate", json=mutation)
        resp.raise_for_status()
        return resp.json() if resp.text.strip() else {"ok": True}

    async def get_state(self) -> dict[str, Any]:
        resp = await self._http.get("/admin/state")
        resp.raise_for_status()
        return resp.json()

    async def get_audit(self) -> Any:
        resp = await self._http.get("/admin/audit")
        resp.raise_for_status()
        return resp.json()
