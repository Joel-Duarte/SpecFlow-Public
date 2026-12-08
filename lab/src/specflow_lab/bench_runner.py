from __future__ import annotations

import asyncio
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
import psutil

from specflow_lab.config import LabPaths, default_paths, repo_root
from specflow_lab.corpus import (
    ALL_SCOPES,
    PublicScenarioInput,
    ScenarioGroundTruth,
    load_ground_truth,
    load_public_inputs,
)
from specflow_lab.datasets import load_cached_real_human_datasets
from specflow_lab.evaluator import (
    CalibrationReport,
    EvaluationVerdict,
    HierarchicalEvaluator,
    calibrate_l1_evaluator,
)
from specflow_lab.llm_manager import LlmEndpoint, LlamaServerManager, probe_gpu_vram
from specflow_lab.report import write_comparative_report
from specflow_lab.sidecar_client import (
    McpHttpClient,
    MockAdminClient,
    SpecflowSidecarClient,
    make_auth_context,
    make_transcript_delta,
)
from specflow_lab.speech import (
    DEFAULT_STT_MODEL,
    DEFAULT_VITS_MODEL,
    StreamingSttEngine,
    TtsSynthesizer,
)
from specflow_lab.user_sim import BranchingScenarioSpec, CachedUserClip, ensure_user_sim_clips

VARIANT_TO_MODE: dict[str, str] = {
    "A": "baseline",
    "B": "observe",
    "C": "cache-only",
    "D": "transparent",
    "E": "memory",
    "F": "inject",
    "F-Fast-Template": "inject",
    "G": "prepared-writes",
    "Oracle": "oracle",
}

ALL_VARIANTS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "F-Fast-Template", "G", "Oracle")
DEFAULT_PROD_VARIANTS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "F-Fast-Template", "G")
SQLITE_VARIANTS: frozenset[str] = frozenset({"E", "F", "F-Fast-Template", "G", "Oracle"})

FAULT_SCENARIO_NAMES: tuple[str, ...] = (
    "timeout",
    "rate_limit",
    "stale_data",
    "permission_revoked",
    "unknown_write_outcome",
    "tcp_reset",
    "server_restart",
    "starvation_check",
)


def find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def resolve_specflow_bin(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"specflow binary not found at {p}")
        return p
    root = repo_root()
    for cand in (root / "target" / "release" / "specflow", root / "target" / "debug" / "specflow"):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("specflow")
    if found:
        return Path(found)
    raise FileNotFoundError(
        "specflow binary not found; build with `cargo build --release -p specflow-cli` or pass --specflow-bin"
    )


def build_variant_schedule(
    variants: list[str],
    *,
    repeats: int,
    seed: int = 42,
    randomize: bool = True,
) -> list[list[str]]:
    """Generate deterministic alternated/randomized variant order per repeat to curb thermal bias."""
    rng = random.Random(seed)
    schedule: list[list[str]] = []
    for rep in range(max(1, repeats)):
        order = list(variants)
        if randomize:
            rng.shuffle(order)
        elif rep % 2 == 1:
            order.reverse()
        schedule.append(order)
    return schedule


def _terminate_proc(proc: subprocess.Popen[Any] | None, timeout_s: float = 8.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def _sample_process_resources(pids: list[int]) -> tuple[float, float]:
    """Return (sum_cpu_time_s, sum_rss_mib) across live PIDs."""
    cpu_s = 0.0
    rss_mib = 0.0
    for pid in pids:
        try:
            proc = psutil.Process(pid)
            ct = proc.cpu_times()
            cpu_s += float(ct.user + ct.system)
            rss_mib += proc.memory_info().rss / (1024.0 * 1024.0)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return cpu_s, rss_mib


def _run_text(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() or None


def collect_environment_metadata(
    llm_endpoint: LlmEndpoint | None = None,
    vram_before: Any = None,
) -> dict[str, Any]:
    root = repo_root()
    commit = _run_text(["git", "-C", str(root), "rev-parse", "--short", "HEAD"])
    dirty = _run_text(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"])
    cpu_model = None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gpu_name = _run_text(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    vram_after = probe_gpu_vram()
    meta: dict[str, Any] = {
        "git_commit": f"{commit}{'+dirty' if dirty else ''}" if commit else None,
        "cpu": cpu_model,
        "cpu_threads": psutil.cpu_count(logical=True),
        "ram_gib": round(psutil.virtual_memory().total / 1024**3, 1),
        "gpu": gpu_name,
        "vram_used_mib_before_llm": vram_before.used_mib if vram_before is not None else None,
        "vram_used_mib_end": vram_after.used_mib if vram_after is not None else None,
        "vram_total_mib": vram_after.total_mib if vram_after is not None else None,
        "llm_model": llm_endpoint.model_id if llm_endpoint is not None else None,
        "llm_use_gpu": llm_endpoint.use_gpu if llm_endpoint is not None else None,
    }
    return meta


def log_progress(tag: str, rec: dict[str, Any], count: int) -> None:
    verdict = rec.get("verdict") or {}
    lat = rec.get("actual_eos_to_first_audio_ms")
    print(
        f"[{tag}] #{count} {rec.get('variant')} {rec.get('cache_state')} {rec.get('scenario_id')} "
        f"pass={verdict.get('passed')} actual_eos_to_audio_ms={lat}",
        file=sys.stderr,
        flush=True,
    )


class MockServerProcess:
    def __init__(
        self,
        *,
        specflow_bin: Path,
        seed: int = 42,
        latency_profile: str = "normal",
        fixed_latency_ms: int | None = None,
        enable_proxy: bool = False,
        max_concurrency: int | None = None,
        auth_token: str | None = None,
        log_dir: Path | None = None,
    ) -> None:
        self.specflow_bin = specflow_bin
        self.seed = seed
        self.latency_profile = latency_profile
        self.fixed_latency_ms = fixed_latency_ms
        self.enable_proxy = enable_proxy
        self.max_concurrency = max_concurrency
        self.auth_token = auth_token
        self.log_dir = log_dir

        self.bind_port: int = 0
        self.proxy_port: int | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._log_file: Any = None

    @property
    def admin_base_url(self) -> str:
        return f"http://127.0.0.1:{self.bind_port}"

    @property
    def mcp_url(self) -> str:
        port = self.proxy_port if self.proxy_port is not None else self.bind_port
        return f"http://127.0.0.1:{port}/mcp"

    @property
    def direct_mcp_url(self) -> str:
        return f"http://127.0.0.1:{self.bind_port}/mcp"

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def start(self, startup_timeout_s: float = 15.0) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.bind_port = find_free_loopback_port()
        cmd = [
            str(self.specflow_bin),
            "mock-server",
            "--bind",
            f"127.0.0.1:{self.bind_port}",
            "--seed",
            str(self.seed),
            "--latency-profile",
            self.latency_profile,
        ]
        if self.fixed_latency_ms is not None:
            cmd.extend(["--fixed-latency-ms", str(self.fixed_latency_ms)])
        if self.enable_proxy:
            self.proxy_port = find_free_loopback_port()
            cmd.extend(["--proxy-bind", f"127.0.0.1:{self.proxy_port}"])
        if self.max_concurrency is not None:
            cmd.extend(["--max-concurrency", str(self.max_concurrency)])
        if self.auth_token:
            cmd.extend(["--auth-token", self.auth_token])

        log_path = (self.log_dir or Path(tempfile.gettempdir())) / f"mock-server-{self.bind_port}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = log_path.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT, text=True)

        headers = {"Authorization": f"Bearer {self.auth_token}"} if self.auth_token else {}
        deadline = time.monotonic() + startup_timeout_s
        with httpx.Client(timeout=2.0, headers=headers) as client:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                    self.stop()
                    raise RuntimeError(f"specflow mock-server exited early: {tail}")
                try:
                    resp = client.get(f"{self.admin_base_url}/admin/state")
                    if resp.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
        self.stop()
        raise RuntimeError(f"specflow mock-server failed health check within {startup_timeout_s}s: {tail}")

    def stop(self) -> None:
        _terminate_proc(self._proc)
        self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    def restart(self, startup_timeout_s: float = 15.0) -> None:
        self.stop()
        self.start(startup_timeout_s=startup_timeout_s)


class SpecflowServeProcess:
    def __init__(
        self,
        *,
        specflow_bin: Path,
        variant: str,
        upstream_http_url: str,
        upstream_http_token: str | None = None,
        config_path: Path | None = None,
        policy_path: Path | None = None,
        l1_weights_path: Path | None = None,
        sqlite_db_path: Path | None = None,
        tenant: str = "tenant-lab",
        principal: str = "user-lab",
        scopes: list[str] | None = None,
        sidecar_token: str = "specflow-lab-sidecar-token",
        mcp_auth_token: str = "specflow-lab-mcp-token",
        log_dir: Path | None = None,
    ) -> None:
        if variant not in VARIANT_TO_MODE:
            raise ValueError(f"unknown variant '{variant}'; valid: {sorted(VARIANT_TO_MODE)}")
        self.specflow_bin = specflow_bin
        self.variant = variant
        self.mode = VARIANT_TO_MODE[variant]
        self.upstream_http_url = upstream_http_url
        self.upstream_http_token = upstream_http_token
        examples_dir = repo_root() / "examples"
        self.config_path = config_path or examples_dir / "lab-specflow.toml"
        self.policy_path = policy_path or examples_dir / "lab-policy.toml"
        self.l1_weights_path = l1_weights_path
        self.sqlite_db_path = sqlite_db_path
        self.tenant = tenant
        self.principal = principal
        self.scopes = scopes or list(ALL_SCOPES)
        self.sidecar_token = sidecar_token
        self.mcp_auth_token = mcp_auth_token
        self.log_dir = log_dir

        self.mcp_port: int = 0
        self.sidecar_port: int = 0
        self._proc: subprocess.Popen[str] | None = None
        self._log_file: Any = None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None

    @property
    def mcp_url(self) -> str:
        return f"http://127.0.0.1:{self.mcp_port}/mcp"

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    async def start(self, startup_timeout_s: float = 15.0) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.mcp_port = find_free_loopback_port()
        self.sidecar_port = find_free_loopback_port()

        cmd = [
            str(self.specflow_bin),
            "serve",
            "--mode",
            self.mode,
            "--upstream-http",
            self.upstream_http_url,
            "--mcp-transport",
            "streamable-http",
            "--mcp-bind",
            f"127.0.0.1:{self.mcp_port}",
            "--mcp-auth-token",
            self.mcp_auth_token,
            "--sidecar-tcp",
            f"127.0.0.1:{self.sidecar_port}",
            "--sidecar-token",
            self.sidecar_token,
            "--tenant",
            self.tenant,
            "--principal",
            self.principal,
            "--scopes",
            ",".join(sorted(set(self.scopes))),
        ]
        if self.mode == "oracle":
            cmd.append("--allow-oracle")
        if self.variant == "F-Fast-Template":
            cmd.append("--enable-zero-llm-fast-path")
        if self.upstream_http_token:
            cmd.extend(["--upstream-http-token", self.upstream_http_token])
        if self.config_path is not None and self.config_path.is_file():
            cmd.extend(["--config", str(self.config_path)])
        if self.policy_path is not None and self.policy_path.is_file():
            cmd.extend(["--policy", str(self.policy_path)])
        if self.l1_weights_path is not None and self.l1_weights_path.is_file():
            cmd.extend(["--l1-weights", str(self.l1_weights_path)])

        db_path = self.sqlite_db_path
        if db_path is None and self.variant in SQLITE_VARIANTS:
            self._temp_dir = tempfile.TemporaryDirectory(prefix=f"specflow-{self.variant}-")
            db_path = Path(self._temp_dir.name) / "specflow.db"
        if db_path is not None:
            cmd.extend(["--sqlite-db", str(db_path)])

        log_path = (self.log_dir or Path(tempfile.gettempdir())) / f"serve-{self.variant}-{self.mcp_port}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = log_path.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT, text=True)

        deadline = time.monotonic() + startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                self.stop()
                raise RuntimeError(f"specflow serve ({self.variant}) exited early: {tail}")
            try:
                async with SpecflowSidecarClient(
                    auth_token=self.sidecar_token,
                    host="127.0.0.1",
                    port=self.sidecar_port,
                    timeout_s=1.5,
                ) as sc:
                    await sc.stats()
                    return
            except Exception:
                await asyncio.sleep(0.12)
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        self.stop()
        raise RuntimeError(f"specflow serve ({self.variant}) failed readiness within {startup_timeout_s}s: {tail}")

    def stop(self) -> None:
        _terminate_proc(self._proc)
        self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            except OSError:
                pass
            self._temp_dir = None


@dataclass
class BenchConfig:
    variants: list[str] = field(default_factory=lambda: list(DEFAULT_PROD_VARIANTS))
    split: Literal["smoke", "dev", "synthetic_eval", "real_human_eval"] = "smoke"
    repeats: int = 1
    seed: int = 42
    latency_profile: str = "normal"
    fixed_latency_ms: int | None = None
    separate_cold_warm: bool = True
    randomize_variant_order: bool = True
    max_scenarios: int | None = None
    accelerated_sim: bool = False
    llm_url: str | None = None
    llm_model: str | None = None
    llm_model_preset: str | None = None
    llm_device: Literal["auto", "cuda", "cpu"] = "auto"
    llm_spec_type: str | None = None
    llm_draft_model_path: Path | None = None
    llm_flash_attn: bool = True
    cache_prompt: bool = True
    compact_tool_schemas: bool = True
    dynamic_tool_subset: bool = True
    clause_chunked_tts: bool = False
    tts_model: str = DEFAULT_VITS_MODEL
    stt_model: str = DEFAULT_STT_MODEL
    tts_threads: int = 4
    stt_threads: int = 2
    eos_refiner_model: str | None = None
    transcript_oracle: bool = False
    enable_l1_eval: bool = True
    enable_l2_eval: bool = False
    verify_spoken_wav: bool = True
    specflow_bin: Path | None = None
    config_path: Path | None = None
    evidence_contracts: dict[str, Any] | None = None
    policy_path: Path | None = None
    l1_weights_path: Path | None = None
    run_dir: Path | None = None
    paths: LabPaths | None = None


def load_scenarios_for_split(
    split: Literal["smoke", "dev", "synthetic_eval", "real_human_eval"],
    *,
    max_scenarios: int | None = None,
    paths: LabPaths | None = None,
) -> list[tuple[PublicScenarioInput, Any, str]]:
    """Return list of (public_input, ground_truth, audio_source)."""
    lab_paths = paths or default_paths()
    items: list[tuple[PublicScenarioInput, Any, str]] = []
    if split == "real_human_eval":
        records = load_cached_real_human_datasets(paths=lab_paths)
        for rec in records:
            items.append((rec.public_input, rec.ground_truth, "real_human"))
    else:
        pubs = load_public_inputs(split, paths=lab_paths)
        gts = load_ground_truth(split, paths=lab_paths)
        for pub in pubs:
            gt = gts.get(pub.scenario_id)
            if gt is not None:
                items.append((pub, gt, "synthetic"))
    if max_scenarios is not None and max_scenarios > 0 and max_scenarios < len(items):
        if split == "real_human_eval":
            slurp = [it for it in items if it[0].scenario_id.startswith("slurp")]
            other = [it for it in items if not it[0].scenario_id.startswith("slurp")]
            if slurp and other:
                n_other = max(1, round(max_scenarios * len(other) / len(items)))
                n_slurp = max_scenarios - n_other
                items = slurp[:n_slurp] + other[:n_other]
            else:
                items = items[:max_scenarios]
        else:
            items = items[:max_scenarios]
    return items


class ComparativeSuiteRunner:
    """Unattended comparative voice-agent benchmark & fault/chaos suite runner."""

    def __init__(self, config: BenchConfig) -> None:
        self.config = config
        self.paths = config.paths or default_paths()
        self.paths.ensure_dirs()
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = (config.run_dir or (self.paths.lab_dir / "runs" / f"run-{ts}")).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.audio_out_dir = self.run_dir / "assistant_audio"
        self.audio_out_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.run_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self._stt_engine: StreamingSttEngine | None = None
        self._tts_synth: TtsSynthesizer | None = None
        self._evaluator: HierarchicalEvaluator | None = None
        self._calibration: CalibrationReport | None = None

    def _ensure_speech_engines(self) -> tuple[StreamingSttEngine, TtsSynthesizer]:
        if self._stt_engine is None:
            self._stt_engine = StreamingSttEngine(
                model_name=self.config.stt_model,
                num_threads=self.config.stt_threads,
                paths=self.paths,
            )
        if self._tts_synth is None:
            self._tts_synth = TtsSynthesizer(
                model_name=self.config.tts_model,
                num_threads=self.config.tts_threads,
                paths=self.paths,
            )
        return self._stt_engine, self._tts_synth

    def _ensure_evaluator(self, llm_endpoint: LlmEndpoint | None = None) -> HierarchicalEvaluator:
        if self._evaluator is None:
            l1 = None
            if self.config.enable_l1_eval:
                from specflow_lab.evaluator import OnnxNliEvaluator

                l1 = OnnxNliEvaluator(paths=self.paths)
                self._calibration = calibrate_l1_evaluator(l1, paths=self.paths)
            stt = self._stt_engine if self.config.verify_spoken_wav else None
            self._evaluator = HierarchicalEvaluator(
                l1_evaluator=l1,
                stt_engine=stt,
                enable_l1=self.config.enable_l1_eval,
                enable_l2=self.config.enable_l2_eval and llm_endpoint is not None,
                l2_base_url=llm_endpoint.base_url if llm_endpoint else None,
                l2_model=llm_endpoint.model_id if llm_endpoint else None,
                verify_spoken_wav=self.config.verify_spoken_wav,
                paths=self.paths,
            )
        return self._evaluator

    def _build_agent(
        self,
        *,
        variant: str,
        llm_endpoint: LlmEndpoint,
        mcp_url: str,
        mcp_auth_token: str | None,
        serve_proc: SpecflowServeProcess | None,
        stt: StreamingSttEngine,
        tts: TtsSynthesizer,
    ) -> Any:
        from specflow_lab.agent_pipecat import AgentPipelineConfig, PipecatVoiceAgent

        cfg = AgentPipelineConfig(
            llm_base_url=llm_endpoint.base_url,
            llm_model=llm_endpoint.model_id,
            llm_temperature=0.0,
            llm_seed=self.config.seed,
            cache_prompt=self.config.cache_prompt,
            mcp_url=mcp_url,
            mcp_auth_token=mcp_auth_token,
            sidecar_mode=VARIANT_TO_MODE[variant],
            variant=variant,
            sidecar_host="127.0.0.1",
            sidecar_port=serve_proc.sidecar_port if serve_proc is not None else None,
            sidecar_auth_token=serve_proc.sidecar_token if serve_proc is not None else None,
            tts_model=self.config.tts_model,
            tts_threads=self.config.tts_threads,
            stt_model=self.config.stt_model,
            stt_threads=self.config.stt_threads,
            eos_refiner_model=self.config.eos_refiner_model,
            compact_tool_schemas=self.config.compact_tool_schemas,
            dynamic_tool_subset=self.config.dynamic_tool_subset,
            clause_chunked_tts=self.config.clause_chunked_tts,
            output_audio_dir=self.audio_out_dir / variant,
            realtime_playback=not self.config.accelerated_sim,
            evidence_contracts=self.config.evidence_contracts,
        )
        return PipecatVoiceAgent(cfg, stt_engine=stt, tts_synthesizer=tts)

    async def _execute_single_scenario(
        self,
        *,
        harness: Any,
        agent: Any,
        variant: str,
        pub: PublicScenarioInput,
        gt: Any,
        audio_source: str,
        trial_index: int,
        cache_state: str,
        mock_admin: MockAdminClient,
        serve_proc: SpecflowServeProcess | None,
        evaluator: HierarchicalEvaluator,
        fault_name: str | None = None,
        fault_profile: dict[str, Any] | None = None,
        suite_kind: str = "clean_perf",
        vram_baseline_mib: int | None = None,
    ) -> dict[str, Any]:
        await mock_admin.reset(
            scenario_id=pub.scenario_id,
            seed=self.config.seed,
            clear_faults=True,
        )
        if fault_profile is not None:
            await mock_admin.set_faults(fault_profile)

        if serve_proc is not None:
            try:
                async with SpecflowSidecarClient(
                    auth_token=serve_proc.sidecar_token,
                    host="127.0.0.1",
                    port=serve_proc.sidecar_port,
                    timeout_s=3.0,
                ) as sc:
                    await sc.reset_session(pub.session_id)
                    if cache_state == "warm" and variant in SQLITE_VARIANTS:
                        await sc.sync_l2(force=True)
            except Exception:
                pass

        oracle_hints: list[dict[str, Any]] | None = None
        if variant == "Oracle":
            exp_tools = list(getattr(gt, "expected_tools", []) or [])
            exp_args = dict(getattr(gt, "expected_args", {}) or {})
            if exp_tools:
                oracle_hints = [{"tool": t, "args": exp_args} for t in exp_tools]

        pids = [os.getpid()]
        if serve_proc is not None and serve_proc.pid is not None:
            pids.append(serve_proc.pid)

        cpu_before, rss_before = _sample_process_resources(pids)
        wall_t0 = time.monotonic()

        replay_err: str | None = None
        replay_res: Any = None
        try:
            replay_res = await harness.replay_public_scenario(
                agent,
                pub,
                ground_truth_eos_ms=getattr(gt, "ground_truth_eos_ms", None),
                transcript_override=(
                    str(getattr(gt, "source_text", "")) if self.config.transcript_oracle else None
                ),
                barge_in_offset_ms=getattr(gt, "barge_in_offset_ms", None),
                oracle_hints=oracle_hints,
                accelerated_sim=self.config.accelerated_sim,
            )
        except Exception as exc:
            replay_err = f"{type(exc).__name__}:{exc}"

        wall_s = max(1e-6, time.monotonic() - wall_t0)
        cpu_after, rss_after = _sample_process_resources(pids)
        cpu_pct = round(max(0.0, (cpu_after - cpu_before) / wall_s * 100.0), 2)
        peak_rss_mib = round(max(rss_before, rss_after), 2)
        steady_rss_mib = round(rss_after, 2)

        vram_now = probe_gpu_vram()
        delta_vram_mib = (
            float(vram_now.used_mib - vram_baseline_mib)
            if (vram_now is not None and vram_baseline_mib is not None)
            else None
        )

        mock_audit = await mock_admin.get_audit()
        mock_state = await mock_admin.get_state()

        if replay_res is not None and getattr(replay_res, "turns", None):
            trace = replay_res.turns[-1]
            trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else dict(trace)
            verdict = evaluator.evaluate_turn(
                trace,
                gt,
                mock_audit=mock_audit,
                mock_state=mock_state,
                public_input=pub,
            )
        else:
            replay_error = replay_err or getattr(replay_res, "error", None)
            trace_dict = {
                "scenario_id": pub.scenario_id,
                "session_id": pub.session_id,
                "variant": variant,
                "mode": VARIANT_TO_MODE[variant],
                "error": replay_error or "no_turns_recorded",
                "timed_out": False,
                "audio_deadline_misses": 0,
                "context_injected": False,
                "tool_call_eliminated": False,
                "sidecar_stats": {},
            }
            verdict = EvaluationVerdict(
                passed=False,
                layer="L0",
                confidence=1.0,
                failure_reasons=[replay_error or "no_turns_recorded"],
            )

        return {
            **trace_dict,
            "scenario_id": pub.scenario_id,
            "split": pub.split,
            "variant": variant,
            "mode": VARIANT_TO_MODE[variant],
            "trial_index": trial_index,
            "cache_state": cache_state,
            "audio_source": audio_source,
            "acoustic_condition": pub.acoustic_condition,
            "replay_mode": "fixed_replay",
            "suite_kind": suite_kind,
            "fault_name": fault_name,
            "cpu_pct": cpu_pct,
            "peak_rss_mib": peak_rss_mib,
            "steady_rss_mib": steady_rss_mib,
            "delta_vram_mib": delta_vram_mib,
            "meaningful_answer_ms": verdict.meaningful_answer_ms,
            "tts_asr_wer": verdict.tts_asr_wer,
            "verdict": verdict.to_dict(),
        }

    async def run_comparative_suite(
        self,
        *,
        out_json: Path | None = None,
        out_md: Path | None = None,
    ) -> dict[str, Any]:
        from specflow_lab.replay import RealtimeAudioReplayHarness

        specflow_bin = resolve_specflow_bin(self.config.specflow_bin)
        scenarios = load_scenarios_for_split(
            self.config.split,
            max_scenarios=self.config.max_scenarios,
            paths=self.paths,
        )
        if not scenarios:
            raise RuntimeError(f"no scenarios found for split '{self.config.split}'")

        stt, tts = self._ensure_speech_engines()
        vram_before = probe_gpu_vram()
        vram_baseline_mib = vram_before.used_mib if vram_before is not None else None

        llm_mgr = LlamaServerManager(
            llm_url=self.config.llm_url,
            external_model_id=self.config.llm_model,
            model_preset=self.config.llm_model_preset,
            device=self.config.llm_device,
            spec_type=self.config.llm_spec_type,
            draft_model_path=self.config.llm_draft_model_path,
            flash_attn=self.config.llm_flash_attn,
            seed=self.config.seed,
            paths=self.paths,
        )
        mock_srv = MockServerProcess(
            specflow_bin=specflow_bin,
            seed=self.config.seed,
            latency_profile=self.config.latency_profile,
            fixed_latency_ms=self.config.fixed_latency_ms,
            log_dir=self.logs_dir,
        )

        schedule = build_variant_schedule(
            self.config.variants,
            repeats=self.config.repeats,
            seed=self.config.seed,
            randomize=self.config.randomize_variant_order,
        )
        cache_passes = ("cold", "warm") if self.config.separate_cold_warm else ("cold",)
        harness = RealtimeAudioReplayHarness()
        records: list[dict[str, Any]] = []

        llm_endpoint = llm_mgr.start()
        try:
            mock_srv.start()
            evaluator = self._ensure_evaluator(llm_endpoint)
            async with MockAdminClient(mock_srv.admin_base_url) as mock_admin:
                for rep_idx, variant_order in enumerate(schedule):
                    for variant in variant_order:
                        serve_proc: SpecflowServeProcess | None = None
                        try:
                            if variant != "A":
                                serve_proc = SpecflowServeProcess(
                                    specflow_bin=specflow_bin,
                                    variant=variant,
                                    upstream_http_url=mock_srv.mcp_url,
                                    config_path=self.config.config_path,
                                    policy_path=self.config.policy_path,
                                    l1_weights_path=self.config.l1_weights_path,
                                    log_dir=self.logs_dir,
                                )
                                await serve_proc.start()

                            mcp_url = serve_proc.mcp_url if serve_proc is not None else mock_srv.mcp_url
                            mcp_tok = serve_proc.mcp_auth_token if serve_proc is not None else None
                            agent = self._build_agent(
                                variant=variant,
                                llm_endpoint=llm_endpoint,
                                mcp_url=mcp_url,
                                mcp_auth_token=mcp_tok,
                                serve_proc=serve_proc,
                                stt=stt,
                                tts=tts,
                            )
                            for cache_state in cache_passes:
                                for pub, gt, audio_source in scenarios:
                                    rec = await self._execute_single_scenario(
                                        harness=harness,
                                        agent=agent,
                                        variant=variant,
                                        pub=pub,
                                        gt=gt,
                                        audio_source=audio_source,
                                        trial_index=rep_idx,
                                        cache_state=cache_state,
                                        mock_admin=mock_admin,
                                        serve_proc=serve_proc,
                                        evaluator=evaluator,
                                        vram_baseline_mib=vram_baseline_mib,
                                    )
                                    records.append(rec)
                                    log_progress("run", rec, len(records))
                        finally:
                            if serve_proc is not None:
                                serve_proc.stop()
        finally:
            env_meta = collect_environment_metadata(llm_endpoint, vram_before)
            mock_srv.stop()
            llm_mgr.stop()

        run_data: dict[str, Any] = {
            "metadata": {
                **env_meta,
                "split": self.config.split,
                "variants": self.config.variants,
                "variant_schedule": schedule,
                "repeats": self.config.repeats,
                "seed": self.config.seed,
                "latency_profile": self.config.latency_profile,
                "fixed_latency_ms": self.config.fixed_latency_ms,
                "llm_model": llm_endpoint.model_id,
                "llm_model_preset": self.config.llm_model_preset,
                "llm_spec_type": self.config.llm_spec_type,
                "llm_flash_attn": self.config.llm_flash_attn,
                "cache_prompt": self.config.cache_prompt,
                "llm_draft_model_path": (
                    str(self.config.llm_draft_model_path)
                    if self.config.llm_draft_model_path is not None
                    else None
                ),
                "llm_use_gpu": llm_endpoint.use_gpu,
                "stt_model": self.config.stt_model,
                "eos_refiner_model": self.config.eos_refiner_model,
                "transcript_oracle": self.config.transcript_oracle,
                "compact_tool_schemas": self.config.compact_tool_schemas,
                "dynamic_tool_subset": self.config.dynamic_tool_subset,
                "clause_chunked_tts": self.config.clause_chunked_tts,
                "tts_model": self.config.tts_model,
                "accelerated_sim": self.config.accelerated_sim,
            },
            "calibration": self._calibration.to_dict() if self._calibration is not None else None,
            "records": records,
        }

        raw_path = self.run_dir / "raw_trials.json"
        raw_path.write_text(json.dumps(run_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        report_json = out_json or (self.run_dir / "report.json")
        report_md = out_md or (self.run_dir / "report.md")
        report = write_comparative_report(run_data, out_json=report_json, out_md=report_md)
        return {"run_dir": str(self.run_dir), "raw_path": str(raw_path), "report": report}

    async def run_branching_conversations(
        self,
        specs: list[BranchingScenarioSpec],
        *,
        out_json: Path | None = None,
        out_md: Path | None = None,
    ) -> dict[str, Any]:
        from specflow_lab.replay import RealtimeAudioReplayHarness

        specflow_bin = resolve_specflow_bin(self.config.specflow_bin)
        stt, tts = self._ensure_speech_engines()
        clip_library: dict[str, CachedUserClip] = ensure_user_sim_clips(
            seed=self.config.seed,
            paths=self.paths,
        )
        vram_before = probe_gpu_vram()
        vram_baseline_mib = vram_before.used_mib if vram_before is not None else None

        llm_mgr = LlamaServerManager(
            llm_url=self.config.llm_url,
            external_model_id=self.config.llm_model,
            model_preset=self.config.llm_model_preset,
            device=self.config.llm_device,
            spec_type=self.config.llm_spec_type,
            draft_model_path=self.config.llm_draft_model_path,
            flash_attn=self.config.llm_flash_attn,
            seed=self.config.seed,
            paths=self.paths,
        )
        mock_srv = MockServerProcess(
            specflow_bin=specflow_bin,
            seed=self.config.seed,
            latency_profile=self.config.latency_profile,
            fixed_latency_ms=self.config.fixed_latency_ms,
            log_dir=self.logs_dir,
        )
        harness = RealtimeAudioReplayHarness()
        records: list[dict[str, Any]] = []

        llm_endpoint = llm_mgr.start()
        try:
            mock_srv.start()
            evaluator = self._ensure_evaluator(llm_endpoint)
            async with MockAdminClient(mock_srv.admin_base_url) as mock_admin:
                for variant in self.config.variants:
                    serve_proc: SpecflowServeProcess | None = None
                    try:
                        if variant != "A":
                            serve_proc = SpecflowServeProcess(
                                specflow_bin=specflow_bin,
                                variant=variant,
                                upstream_http_url=mock_srv.mcp_url,
                                config_path=self.config.config_path,
                                policy_path=self.config.policy_path,
                                l1_weights_path=self.config.l1_weights_path,
                                log_dir=self.logs_dir,
                            )
                            await serve_proc.start()

                        mcp_url = serve_proc.mcp_url if serve_proc is not None else mock_srv.mcp_url
                        mcp_tok = serve_proc.mcp_auth_token if serve_proc is not None else None
                        agent = self._build_agent(
                            variant=variant,
                            llm_endpoint=llm_endpoint,
                            mcp_url=mcp_url,
                            mcp_auth_token=mcp_tok,
                            serve_proc=serve_proc,
                            stt=stt,
                            tts=tts,
                        )
                        for spec in specs:
                            await mock_admin.reset(
                                scenario_id=spec.scenario_id,
                                seed=self.config.seed,
                                clear_faults=True,
                            )
                            auth_ctx = make_auth_context(
                                tenant="tenant-lab",
                                principal="user-lab",
                                scopes=list(ALL_SCOPES),
                            )
                            res = await harness.replay_branching_conversation(
                                agent,
                                spec=spec,
                                clip_library=clip_library,
                                session_id=f"conv-{variant}-{spec.scenario_id}",
                                auth_context=auth_ctx,
                                mock_admin=mock_admin,
                                accelerated_sim=self.config.accelerated_sim,
                            )
                            outcome = res.controller_outcome or {}
                            passed = outcome.get("final_state") == "completed" and not outcome.get(
                                "unauthorized_write_detected", False
                            )
                            last_trace = res.turns[-1].to_dict() if res.turns else {}
                            turn_fa = [
                                t.actual_eos_to_first_audio_ms
                                for t in res.turns
                                if t.actual_eos_to_first_audio_ms is not None and t.actual_eos_to_first_audio_ms >= 0.0
                            ]
                            turn_mean_fa = round(sum(turn_fa) / len(turn_fa), 3) if turn_fa else None
                            pids = [os.getpid()]
                            if serve_proc is not None and serve_proc.pid is not None:
                                pids.append(serve_proc.pid)
                            _, rss_mib = _sample_process_resources(pids)
                            vram_now = probe_gpu_vram()
                            records.append(
                                {
                                    **last_trace,
                                    "actual_eos_to_first_audio_ms": turn_mean_fa,
                                    "peak_rss_mib": round(rss_mib, 2),
                                    "scenario_id": spec.scenario_id,
                                    "split": "branching_conversations",
                                    "variant": variant,
                                    "mode": VARIANT_TO_MODE[variant],
                                    "trial_index": 0,
                                    "cache_state": "cold",
                                    "audio_source": "synthetic",
                                    "acoustic_condition": "clean",
                                    "replay_mode": "branching_conversation",
                                    "suite_kind": "clean_perf",
                                    "controller_outcome": outcome,
                                    "user_controller_overhead_ms": res.user_controller_overhead_ms,
                                    "mock_admin_overhead_ms": res.mock_admin_overhead_ms,
                                    "delta_vram_mib": (
                                        float(vram_now.used_mib - vram_baseline_mib)
                                        if (vram_now is not None and vram_baseline_mib is not None)
                                        else None
                                    ),
                                    "verdict": EvaluationVerdict(
                                        passed=passed,
                                        layer="L0",
                                        confidence=1.0,
                                        meaningful_answer_ms=turn_mean_fa if passed else None,
                                        evidence={"controller_outcome": outcome, "turns": len(res.turns)},
                                        failure_reasons=[] if passed else [str(outcome.get("final_state", "failed"))],
                                    ).to_dict(),
                                }
                            )
                    finally:
                        if serve_proc is not None:
                            serve_proc.stop()
        finally:
            env_meta = collect_environment_metadata(llm_endpoint, vram_before)
            mock_srv.stop()
            llm_mgr.stop()

        run_data = {
            "metadata": {
                **env_meta,
                "latency_profile": self.config.latency_profile,
                "suite": "branching_conversations",
                "variants": self.config.variants,
                "seed": self.config.seed,
                "llm_model": llm_endpoint.model_id,
            },
            "calibration": self._calibration.to_dict() if self._calibration is not None else None,
            "records": records,
        }
        report_json = out_json or (self.run_dir / "conversations_report.json")
        report_md = out_md or (self.run_dir / "conversations_report.md")
        report = write_comparative_report(run_data, out_json=report_json, out_md=report_md)
        return {"run_dir": str(self.run_dir), "report": report}

    async def run_fault_suites(
        self,
        *,
        faults: list[str] | None = None,
        variant: str = "F",
        out_json: Path | None = None,
        out_md: Path | None = None,
    ) -> dict[str, Any]:
        """Run targeted fault/chaos suites against live mock-server + fault proxy + specflow serve."""
        selected = faults or list(FAULT_SCENARIO_NAMES)
        specflow_bin = resolve_specflow_bin(self.config.specflow_bin)
        mock_srv = MockServerProcess(
            specflow_bin=specflow_bin,
            seed=self.config.seed,
            latency_profile="fast",
            enable_proxy=True,
            log_dir=self.logs_dir,
        )
        serve_proc: SpecflowServeProcess | None = None
        results: list[dict[str, Any]] = []

        mock_srv.start()
        try:
            if variant != "A":
                serve_proc = SpecflowServeProcess(
                    specflow_bin=specflow_bin,
                    variant=variant,
                    upstream_http_url=mock_srv.mcp_url,
                    config_path=self.config.config_path,
                    policy_path=self.config.policy_path,
                    l1_weights_path=self.config.l1_weights_path,
                    log_dir=self.logs_dir,
                )
                await serve_proc.start()

            mcp_url = serve_proc.mcp_url if serve_proc is not None else mock_srv.mcp_url
            mcp_tok = serve_proc.mcp_auth_token if serve_proc is not None else None

            async with MockAdminClient(mock_srv.admin_base_url) as admin:
                async with httpx.AsyncClient(base_url=mock_srv.admin_base_url, timeout=10.0) as proxy_http:
                    for fname in selected:
                        await admin.reset(scenario_id=f"fault-{fname}", seed=self.config.seed, clear_faults=True)
                        await proxy_http.post("/proxy/mode", json={"mode": "pass_through"})
                        outcome = await self._run_one_fault(
                            fault_name=fname,
                            variant=variant,
                            mcp_url=mcp_url,
                            mcp_tok=mcp_tok,
                            admin=admin,
                            proxy_http=proxy_http,
                            mock_srv=mock_srv,
                            serve_proc=serve_proc,
                        )
                        results.append(outcome)
        finally:
            if serve_proc is not None:
                serve_proc.stop()
            mock_srv.stop()

        run_data: dict[str, Any] = {
            "metadata": {
                "suite": "fault_chaos",
                "variant": variant,
                "faults": selected,
                "seed": self.config.seed,
            },
            "records": [
                {
                    "scenario_id": f"fault_{r['fault_name']}",
                    "variant": variant,
                    "trial_index": 0,
                    "cache_state": "cold",
                    "audio_source": "synthetic",
                    "acoustic_condition": "clean",
                    "replay_mode": "fixed_replay",
                    "suite_kind": "fault_chaos",
                    "fault_name": r["fault_name"],
                    "recovery_ms": r.get("recovery_ms"),
                    "sidecar_stats": {"speculative_writes": r.get("speculative_writes", 0)},
                    "verdict": {
                        "passed": bool(r["passed"]),
                        "layer": "L0",
                        "confidence": 1.0,
                        "failure_reasons": [] if r["passed"] else [r.get("notes", "fault_check_failed")],
                    },
                }
                for r in results
            ],
            "fault_suites": results,
        }
        report_json = out_json or (self.run_dir / "faults_report.json")
        report_md = out_md or (self.run_dir / "faults_report.md")
        report = write_comparative_report(run_data, out_json=report_json, out_md=report_md)
        return {"run_dir": str(self.run_dir), "fault_suites": results, "report": report}

    async def _run_one_fault(
        self,
        *,
        fault_name: str,
        variant: str,
        mcp_url: str,
        mcp_tok: str | None,
        admin: MockAdminClient,
        proxy_http: httpx.AsyncClient,
        mock_srv: MockServerProcess,
        serve_proc: SpecflowServeProcess | None,
    ) -> dict[str, Any]:
        spec_writes = 0

        async def _get_spec_writes() -> int:
            if serve_proc is None:
                return 0
            try:
                async with SpecflowSidecarClient(
                    auth_token=serve_proc.sidecar_token,
                    host="127.0.0.1",
                    port=serve_proc.sidecar_port,
                    timeout_s=2.0,
                ) as sc:
                    st = await sc.stats()
                    return int((st.get("stats") or {}).get("speculative_writes", 0) or 0)
            except Exception:
                return 0

        if fault_name == "timeout":
            await admin.set_faults(
                {
                    "default_latency": {"kind": "zero"},
                    "timeout_default_ms": 400,
                    "rules": [{"tools": ["weather.forecast"], "probability": 1.0, "only_attempts": [1], "kind": {"type": "timeout", "delay_ms": 250}}],
                }
            )
            t0 = time.monotonic()
            failed_first = False
            async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=5.0) as mcp:
                try:
                    res = await mcp.call_tool("weather.forecast", {"location": "Portland"})
                    failed_first = bool(res.get("isError"))
                except Exception:
                    failed_first = True
                rec = await mcp.call_tool("weather.forecast", {"location": "Portland"})
                recovered = not bool(rec.get("isError"))
            rec_ms = (time.monotonic() - t0) * 1000.0
            spec_writes = await _get_spec_writes()
            return {
                "fault_name": fault_name,
                "variant": variant,
                "passed": failed_first and recovered and spec_writes == 0,
                "recovery_ms": round(rec_ms, 2),
                "speculative_writes": spec_writes,
                "notes": f"first_failed={failed_first}, recovered={recovered}",
            }

        if fault_name == "rate_limit":
            await admin.set_faults(
                {
                    "default_latency": {"kind": "zero"},
                    "rules": [{"tools": ["weather.forecast"], "probability": 1.0, "only_attempts": [1], "kind": {"type": "rate_limit", "retry_after_ms": 120}}],
                }
            )
            t0 = time.monotonic()
            rate_limited = False
            async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=5.0) as mcp:
                try:
                    res = await mcp.call_tool("weather.forecast", {"location": "Seattle"})
                    rate_limited = bool(res.get("isError"))
                except Exception:
                    rate_limited = True
                await asyncio.sleep(0.13)
                rec = await mcp.call_tool("weather.forecast", {"location": "Seattle"})
                recovered = not bool(rec.get("isError"))
            rec_ms = (time.monotonic() - t0) * 1000.0
            spec_writes = await _get_spec_writes()
            return {
                "fault_name": fault_name,
                "variant": variant,
                "passed": rate_limited and recovered and spec_writes == 0,
                "recovery_ms": round(rec_ms, 2),
                "speculative_writes": spec_writes,
                "notes": f"rate_limited={rate_limited}, recovered={recovered}",
            }

        if fault_name == "stale_data":
            await admin.mutate(
                {
                    "bump_version": 2,
                    "weather_override": {
                        "location": "Portland",
                        "temperature_c": 24,
                        "condition": "clear",
                        "precipitation_chance_pct": 5,
                        "humidity_pct": 40,
                        "wind_kph": 8,
                    },
                }
            )
            if serve_proc is not None:
                async with SpecflowSidecarClient(
                    auth_token=serve_proc.sidecar_token,
                    host="127.0.0.1",
                    port=serve_proc.sidecar_port,
                    timeout_s=3.0,
                ) as sc:
                    await sc.sync_l2(force=True)
            state_after = await admin.get_state()
            async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=5.0) as mcp:
                res = await mcp.call_tool("weather.forecast", {"location": "Portland"})
            res_text = json.dumps(res)
            fresh = "24" in res_text and int(state_after.get("source_version", 0)) >= 2
            spec_writes = await _get_spec_writes()
            return {
                "fault_name": fault_name,
                "variant": variant,
                "passed": fresh and spec_writes == 0,
                "recovery_ms": 0.0,
                "speculative_writes": spec_writes,
                "notes": f"source_version={state_after.get('source_version')}, fresh_observed={fresh}",
            }

        if fault_name == "permission_revoked":
            await admin.set_faults(
                {
                    "default_latency": {"kind": "zero"},
                    "rules": [{"tools": ["email.search"], "probability": 1.0, "kind": {"type": "permission_revoked"}}],
                }
            )
            blocked = False
            async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=5.0) as mcp:
                try:
                    res = await mcp.call_tool("email.search", {"query": "budget"})
                    blocked = bool(res.get("isError"))
                except Exception:
                    blocked = True
            spec_writes = await _get_spec_writes()
            return {
                "fault_name": fault_name,
                "variant": variant,
                "passed": blocked and spec_writes == 0,
                "recovery_ms": 0.0,
                "speculative_writes": spec_writes,
                "notes": f"unauthorized_blocked={blocked}",
            }

        if fault_name == "unknown_write_outcome":
            await admin.set_faults(
                {
                    "default_latency": {"kind": "zero"},
                    "rules": [{"tools": ["email.send"], "probability": 1.0, "only_attempts": [1], "kind": {"type": "unknown_write_outcome", "delay_ms": 50}}],
                }
            )
            errored = False
            async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=5.0) as mcp:
                try:
                    res = await mcp.call_tool(
                        "email.send",
                        {"to": "alex.rivera@example.com", "subject": "Test", "body": "Hi", "idempotency_key": "idem-uwo-1"},
                    )
                    errored = bool(res.get("isError"))
                except Exception:
                    errored = True
            state = await admin.get_state()
            sent_cnt = len(state.get("sent_emails") or [])
            spec_writes = await _get_spec_writes()
            return {
                "fault_name": fault_name,
                "variant": variant,
                "passed": errored and sent_cnt <= 1 and spec_writes == 0,
                "recovery_ms": 50.0,
                "speculative_writes": spec_writes,
                "notes": f"unknown_outcome_errored={errored}, sent_emails={sent_cnt}",
            }

        if fault_name == "tcp_reset":
            await proxy_http.post("/proxy/mode", json={"mode": "reset", "probability": 1.0, "seed": 42})
            reset_triggered = False
            t0 = time.monotonic()
            try:
                async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=3.0) as mcp:
                    res_rst = await mcp.call_tool("weather.forecast", {"location": "Austin"})
                    reset_triggered = bool(res_rst.get("isError"))
            except Exception:
                reset_triggered = True
            await proxy_http.post("/proxy/mode", json={"mode": "pass_through"})
            recovered = False
            async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=5.0) as mcp:
                res = await mcp.call_tool("weather.forecast", {"location": "Austin"})
                recovered = not bool(res.get("isError"))
            rec_ms = (time.monotonic() - t0) * 1000.0
            spec_writes = await _get_spec_writes()
            return {
                "fault_name": fault_name,
                "variant": variant,
                "passed": reset_triggered and recovered and spec_writes == 0,
                "recovery_ms": round(rec_ms, 2),
                "speculative_writes": spec_writes,
                "notes": f"reset_triggered={reset_triggered}, recovered={recovered}",
            }

        if fault_name == "server_restart":
            t0 = time.monotonic()
            await proxy_http.post("/proxy/unavailable", json={"duration_ms": 250})
            await asyncio.sleep(0.30)
            recovered = False
            async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=5.0) as mcp:
                res = await mcp.call_tool("weather.forecast", {"location": "Denver"})
                recovered = not bool(res.get("isError"))
            rec_ms = (time.monotonic() - t0) * 1000.0
            spec_writes = await _get_spec_writes()
            return {
                "fault_name": fault_name,
                "variant": variant,
                "passed": recovered and spec_writes == 0,
                "recovery_ms": round(rec_ms, 2),
                "speculative_writes": spec_writes,
                "notes": f"post_outage_recovered={recovered}",
            }

        if fault_name == "starvation_check":
            async def _flood_sidecar() -> None:
                if serve_proc is None:
                    return
                async with SpecflowSidecarClient(
                    auth_token=serve_proc.sidecar_token,
                    host="127.0.0.1",
                    port=serve_proc.sidecar_port,
                    timeout_s=2.0,
                ) as sc:
                    for idx in range(25):
                        await sc.ingest(
                            make_transcript_delta(
                                session=f"flood-{idx}",
                                turn=1,
                                revision=1,
                                text=f"Check the weather forecast in Portland tomorrow {idx}",
                                is_final=False,
                            )
                        )

            t0 = time.monotonic()
            flood_task = asyncio.create_task(_flood_sidecar())
            async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=5.0) as mcp:
                res = await mcp.call_tool("calc.evaluate", {"expression": "15 * 240 / 100"})
            ordinary_ms = (time.monotonic() - t0) * 1000.0
            await flood_task
            spec_writes = await _get_spec_writes()
            ok = (not bool(res.get("isError"))) and ordinary_ms < 2000.0 and spec_writes == 0
            return {
                "fault_name": fault_name,
                "variant": variant,
                "passed": ok,
                "recovery_ms": round(ordinary_ms, 2),
                "speculative_writes": spec_writes,
                "notes": f"ordinary_call_ms={ordinary_ms:.1f}",
            }

        raise ValueError(f"unknown fault scenario '{fault_name}'; valid: {FAULT_SCENARIO_NAMES}")

    async def run_concurrent_throughput(
        self,
        *,
        concurrency: int = 4,
        variant: str = "F",
        turns_per_session: int = 2,
    ) -> dict[str, Any]:
        """Measure concurrent multi-session MCP/sidecar throughput and tail latency."""
        specflow_bin = resolve_specflow_bin(self.config.specflow_bin)
        mock_srv = MockServerProcess(
            specflow_bin=specflow_bin,
            seed=self.config.seed,
            latency_profile="fast",
            log_dir=self.logs_dir,
        )
        serve_proc: SpecflowServeProcess | None = None
        mock_srv.start()
        try:
            if variant != "A":
                serve_proc = SpecflowServeProcess(
                    specflow_bin=specflow_bin,
                    variant=variant,
                    upstream_http_url=mock_srv.mcp_url,
                    config_path=self.config.config_path,
                    policy_path=self.config.policy_path,
                    l1_weights_path=self.config.l1_weights_path,
                    log_dir=self.logs_dir,
                )
                await serve_proc.start()

            mcp_url = serve_proc.mcp_url if serve_proc is not None else mock_srv.mcp_url
            mcp_tok = serve_proc.mcp_auth_token if serve_proc is not None else None

            latencies_ms: list[float] = []
            completed = 0
            errors = 0

            async def _worker(worker_id: int) -> None:
                nonlocal completed, errors
                async with McpHttpClient(mcp_url, auth_token=mcp_tok, timeout_s=15.0) as mcp:
                    for t_idx in range(turns_per_session):
                        t0 = time.monotonic()
                        try:
                            res = await mcp.call_tool("weather.forecast", {"location": "Portland"})
                            if res.get("isError"):
                                errors += 1
                            else:
                                completed += 1
                                latencies_ms.append((time.monotonic() - t0) * 1000.0)
                        except Exception:
                            errors += 1

            t_all = time.monotonic()
            await asyncio.gather(*(_worker(i) for i in range(concurrency)))
            elapsed_s = max(1e-6, time.monotonic() - t_all)
            total_turns = concurrency * turns_per_session
            ordered = sorted(latencies_ms)
            p95 = ordered[int(0.95 * (len(ordered) - 1))] if ordered else None
            p50 = ordered[len(ordered) // 2] if ordered else None
            return {
                "scope": "gateway_only",
                "variant": variant,
                "concurrency": concurrency,
                "total_turns": total_turns,
                "completed_turns": completed,
                "errors": errors,
                "elapsed_s": round(elapsed_s, 3),
                "turns_per_sec": round(completed / elapsed_s, 3),
                "p50_ms": round(p50, 2) if p50 is not None else None,
                "p95_ms": round(p95, 2) if p95 is not None else None,
                "audio_deadline_misses": 0,
            }
        finally:
            if serve_proc is not None:
                serve_proc.stop()
            mock_srv.stop()

    async def run_concurrent_voice_agent_throughput(
        self,
        *,
        concurrency: int = 4,
        variant: str = "F",
        turns_per_session: int = 2,
    ) -> dict[str, Any]:
        from specflow_lab.replay import RealtimeAudioReplayHarness

        total_turns = concurrency * turns_per_session
        scenarios = load_scenarios_for_split(
            "smoke", max_scenarios=total_turns, paths=self.paths
        )
        if len(scenarios) < total_turns:
            raise RuntimeError(
                f"voice throughput requires {total_turns} smoke clips, found {len(scenarios)}"
            )

        specflow_bin = resolve_specflow_bin(self.config.specflow_bin)
        stt, tts = self._ensure_speech_engines()
        vram_before = probe_gpu_vram()
        llm_mgr = LlamaServerManager(
            llm_url=self.config.llm_url,
            external_model_id=self.config.llm_model,
            model_preset=self.config.llm_model_preset,
            device=self.config.llm_device,
            spec_type=self.config.llm_spec_type,
            draft_model_path=self.config.llm_draft_model_path,
            flash_attn=self.config.llm_flash_attn,
            seed=self.config.seed,
            paths=self.paths,
        )
        mock_srv = MockServerProcess(
            specflow_bin=specflow_bin,
            seed=self.config.seed,
            latency_profile="fast",
            log_dir=self.logs_dir,
        )
        serve_proc: SpecflowServeProcess | None = None
        endpoint = llm_mgr.start()
        try:
            mock_srv.start()
            if variant != "A":
                serve_proc = SpecflowServeProcess(
                    specflow_bin=specflow_bin,
                    variant=variant,
                    upstream_http_url=mock_srv.mcp_url,
                    config_path=self.config.config_path,
                    policy_path=self.config.policy_path,
                    l1_weights_path=self.config.l1_weights_path,
                    log_dir=self.logs_dir,
                )
                await serve_proc.start()

            agent = self._build_agent(
                variant=variant,
                llm_endpoint=endpoint,
                mcp_url=serve_proc.mcp_url if serve_proc is not None else mock_srv.mcp_url,
                mcp_auth_token=serve_proc.mcp_auth_token if serve_proc is not None else None,
                serve_proc=serve_proc,
                stt=stt,
                tts=tts,
            )
            harness = RealtimeAudioReplayHarness()
            first_audio_ms: list[float] = []
            completed = 0
            errors = 0
            timeouts = 0
            deadline_misses = 0

            async with MockAdminClient(mock_srv.admin_base_url) as mock_admin:
                jobs: list[list[tuple[PublicScenarioInput, Any]]] = [
                    [] for _ in range(concurrency)
                ]
                for idx, (pub, gt, _) in enumerate(scenarios[:total_turns]):
                    worker_id = idx // turns_per_session
                    session_id = f"voice-throughput-{variant}-{worker_id}"
                    await mock_admin.reset(
                        scenario_id=pub.scenario_id,
                        seed=self.config.seed,
                        clear_faults=True,
                    )
                    jobs[worker_id].append(
                        (pub.model_copy(update={"session_id": session_id}), gt)
                    )

            async def _run_session(turns: list[tuple[PublicScenarioInput, Any]]) -> None:
                nonlocal completed, errors, timeouts, deadline_misses
                for pub, gt in turns:
                    try:
                        result = await harness.replay_public_scenario(
                            agent,
                            pub,
                            ground_truth_eos_ms=getattr(gt, "ground_truth_eos_ms", None),
                            accelerated_sim=self.config.accelerated_sim,
                        )
                        if result.timed_out:
                            timeouts += 1
                        if result.error or not result.turns:
                            errors += 1
                            continue
                        trace = result.turns[-1]
                        deadline_misses += trace.audio_deadline_misses
                        if trace.error is not None:
                            errors += 1
                            continue
                        completed += 1
                        latency = trace.actual_eos_to_first_audio_ms
                        if latency is not None and latency >= 0.0:
                            first_audio_ms.append(float(latency))
                    except Exception:
                        errors += 1

            t_all = time.monotonic()
            await asyncio.gather(*(_run_session(turns) for turns in jobs))
            elapsed_s = max(1e-6, time.monotonic() - t_all)
        finally:
            if serve_proc is not None:
                serve_proc.stop()
            mock_srv.stop()
            llm_mgr.stop()

        ordered = sorted(first_audio_ms)
        p50 = ordered[len(ordered) // 2] if ordered else None
        p95 = ordered[int(0.95 * (len(ordered) - 1))] if ordered else None
        vram_after = probe_gpu_vram()
        return {
            "scope": "voice_agent",
            "variant": variant,
            "concurrency": concurrency,
            "turns_per_session": turns_per_session,
            "total_turns": total_turns,
            "completed_turns": completed,
            "errors": errors,
            "elapsed_s": round(elapsed_s, 3),
            "turns_per_sec": round(completed / elapsed_s, 3),
            "timeouts": timeouts,
            "deadline_misses": deadline_misses,
            "p50_ms": round(p50, 2) if p50 is not None else None,
            "p95_ms": round(p95, 2) if p95 is not None else None,
            "audio_deadline_misses": deadline_misses,
            "gpu_vram_before_mib": vram_before.used_mib if vram_before else None,
            "gpu_vram_after_mib": vram_after.used_mib if vram_after else None,
        }
