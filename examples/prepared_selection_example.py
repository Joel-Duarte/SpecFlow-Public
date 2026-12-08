from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB_SRC = ROOT / "lab" / "src"
if str(LAB_SRC) not in sys.path:
    sys.path.insert(0, str(LAB_SRC))

from specflow_lab.bench_runner import MockServerProcess, SpecflowServeProcess
from specflow_lab.sidecar_client import (
    MockAdminClient,
    SpecflowSidecarClient,
    make_auth_context,
    make_transcript_delta,
    make_turn_ref,
)

SPECFLOW_BIN = ROOT / "target/release/specflow"


async def main() -> None:
    if not SPECFLOW_BIN.is_file():
        raise FileNotFoundError(f"Build release binary first: cargo build --release -p specflow-cli")

    with tempfile.TemporaryDirectory(prefix="specflow-prep-ex-") as tmp_str:
        tmp = Path(tmp_str)
        cfg = tmp / "specflow.toml"
        cfg.write_text(
            '[engine]\nmax_parallel_tools = 4\nreference_date = "2026-05-12"\n'
            '[prediction]\nbackend = "rules_then_sparse"\nschema_slot_extraction = true\nparallel_arg_hypotheses = true\n'
            '[speculation]\ntransparent_beam = true\npolicy_profile = "adaptive"\n'
            '[context]\nenabled = true\n',
            encoding="utf-8",
        )
        mock = MockServerProcess(specflow_bin=SPECFLOW_BIN, fixed_latency_ms=80)
        mock.start()
        srv = SpecflowServeProcess(
            specflow_bin=SPECFLOW_BIN,
            variant="G",
            upstream_http_url=mock.mcp_url,
            config_path=cfg,
            policy_path=ROOT / "examples/lab-policy.toml",
            scopes=["weather.read", "email.send"],
            sidecar_token="prep-sc",
            mcp_auth_token="prep-mcp",
        )
        await srv.start()
        try:
            async with (
                MockAdminClient(mock.admin_base_url) as admin,
                SpecflowSidecarClient(auth_token=srv.sidecar_token, port=srv.sidecar_port) as sidecar,
            ):
                await admin.reset(scenario_id="prep_ex", seed=42, clear_faults=True)
                t1 = make_turn_ref("prep-session", 1, 1)
                await sidecar.ingest(
                    make_transcript_delta(**t1, text="Check weather in Tokyo tomorrow", is_final=True)
                )
                await asyncio.sleep(0.15)
                snap = (await sidecar.prepared_snapshot(**t1))["snapshot"]
                ready_ids = [r["id"] for r in snap["reads"] if r["status"] == "ready"]
                assert ready_ids, f"Expected prepared reads, got {snap}"
                sel = await sidecar.select_prepared(**t1, ids=ready_ids[:1])
                print("Selected read outcome:", sel["outcomes"][0]["tool"], sel["outcomes"][0]["outcome"])
                assert sel["outcomes"][0]["outcome"] == "served"

                auth_ctx = make_auth_context(
                    tenant=srv.tenant,
                    principal=srv.principal,
                    scopes=["weather.read", "email.send"],
                )
                prep_w = await sidecar.prepare_write(
                    tool="email.send",
                    args={"to": "david@acme.example", "subject": "Report", "body": "Ready"},
                    human_preview="Send email Report to david@acme.example",
                    auth_context=auth_ctx,
                )
                prep_obj = prep_w.get("action") or prep_w
                comm = await sidecar.authorize_commit(
                    action_id=prep_obj["action_id"],
                    plan_hash=prep_obj["plan_hash"],
                    principal=auth_ctx["principal"],
                    auth_context=auth_ctx,
                )
                print("Authorized write state:", comm.get("state"))
                assert comm.get("state") == "committed"
        finally:
            srv.stop()
            mock.stop()


if __name__ == "__main__":
    asyncio.run(main())
