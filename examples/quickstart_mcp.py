from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB_SRC = ROOT / "lab" / "src"
if str(LAB_SRC) not in sys.path:
    sys.path.insert(0, str(LAB_SRC))

from specflow_lab.bench_runner import MockServerProcess, SpecflowServeProcess
from specflow_lab.sidecar_client import (
    McpHttpClient,
    MockAdminClient,
    SpecflowSidecarClient,
    make_transcript_delta,
    make_turn_ref,
)

SPECFLOW_BIN = ROOT / "target/release/specflow"


async def main() -> None:
    if not SPECFLOW_BIN.is_file():
        raise FileNotFoundError(f"Build release binary first: cargo build --release -p specflow-cli")

    with tempfile.TemporaryDirectory(prefix="specflow-quickstart-") as tmp_str:
        tmp = Path(tmp_str)
        cfg = tmp / "specflow.toml"
        cfg.write_text(
            '[engine]\nmax_parallel_tools = 4\nreference_date = "2026-05-12"\n'
            '[prediction]\nbackend = "rules_then_sparse"\nschema_slot_extraction = true\n'
            'max_candidates = 4\nmin_joint_confidence = 0.50\nparallel_arg_hypotheses = true\n'
            '[speculation]\ntransparent_beam = true\npolicy_profile = "balanced"\n'
            'dependent_prediction = "continuous"\ndependent_dispatch = "freshness_aware"\n'
            'max_calls_per_turn = 2\nmax_cost_units_per_turn = 4.0\n'
            '[context]\nenabled = false\n',
            encoding="utf-8",
        )
        mock = MockServerProcess(specflow_bin=SPECFLOW_BIN, fixed_latency_ms=150)
        mock.start()
        srv = SpecflowServeProcess(
            specflow_bin=SPECFLOW_BIN,
            variant="D",
            upstream_http_url=mock.mcp_url,
            config_path=cfg,
            policy_path=ROOT / "examples/lab-policy.toml",
            scopes=["weather.read", "calendar.read"],
            sidecar_token="quickstart-sc",
            mcp_auth_token="quickstart-mcp",
        )
        await srv.start()
        try:
            async with (
                MockAdminClient(mock.admin_base_url) as admin,
                McpHttpClient(srv.mcp_url, auth_token=srv.mcp_auth_token) as mcp,
                SpecflowSidecarClient(auth_token=srv.sidecar_token, port=srv.sidecar_port) as sidecar,
            ):
                await admin.reset(scenario_id="quickstart", seed=42, clear_faults=True)
                t1 = make_turn_ref("qs-session", 1, 1)
                await sidecar.ingest(
                    make_transcript_delta(**t1, text="What is the weather in Tokyo tomorrow?", is_final=True)
                )
                await asyncio.sleep(0.22)
                t0 = time.perf_counter()
                res = await mcp.call_tool("weather.forecast", {"location": "Tokyo", "date": "tomorrow"}, turn=t1)
                wait_ms = (time.perf_counter() - t0) * 1000.0
                print(f"MCP call wait: {wait_ms:.2f} ms (upstream=150 ms), temp={res['structuredContent']['temperature']}")
                assert wait_ms < 20.0, f"Expected <20 ms cache hit, got {wait_ms:.2f} ms"
        finally:
            srv.stop()
            mock.stop()


if __name__ == "__main__":
    asyncio.run(main())
