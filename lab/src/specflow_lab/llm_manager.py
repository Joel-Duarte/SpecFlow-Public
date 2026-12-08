from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from openai import OpenAI

from specflow_lab.config import (
    LabPaths,
    ModelManifestEntry,
    default_paths,
    load_manifest,
    record_manifest_entry,
)

DEFAULT_LLAMA_CPP_TAG = "b12977"
VRAM_MARGIN_MIB = 800


@dataclass(frozen=True)
class GpuVramInfo:
    total_mib: int
    used_mib: int
    free_mib: int


@dataclass(frozen=True)
class LlmModelSpec:
    preset: str
    repo_id: str
    filename: str
    revision: str
    license: str
    estimated_vram_mib: int
    min_free_vram_mib: int


LLM_MODEL_SPECS: dict[str, LlmModelSpec] = {
    "qwen2.5-7b-instruct-q4_k_m": LlmModelSpec(
        preset="qwen2.5-7b-instruct-q4_k_m",
        repo_id="bartowski/Qwen2.5-7B-Instruct-GGUF",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        revision="8911e8a47f92",
        license="Apache-2.0",
        estimated_vram_mib=5400,
        min_free_vram_mib=7500,
    ),
    "qwen2.5-3b-instruct-q4_k_m": LlmModelSpec(
        preset="qwen2.5-3b-instruct-q4_k_m",
        repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
        filename="qwen2.5-3b-instruct-q4_k_m.gguf",
        revision="7dabda4d13d5",
        license="Qwen-Research",
        estimated_vram_mib=2400,
        min_free_vram_mib=2800,
    ),
    "qwen2.5-1.5b-instruct-q4_k_m": LlmModelSpec(
        preset="qwen2.5-1.5b-instruct-q4_k_m",
        repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        revision="91cad51170dc",
        license="Apache-2.0",
        estimated_vram_mib=1300,
        min_free_vram_mib=1500,
    ),
    "qwen3-4b-instruct-2507": LlmModelSpec(
        preset="qwen3-4b-instruct-2507",
        repo_id="bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF",
        filename="Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        revision="main",
        license="Apache-2.0",
        estimated_vram_mib=3200,
        min_free_vram_mib=4200,
    ),
}


@dataclass(frozen=True)
class ModelSelection:
    spec: LlmModelSpec
    use_gpu: bool
    n_gpu_layers: int
    vram_info: GpuVramInfo | None
    reason: str


def probe_gpu_vram() -> GpuVramInfo | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 3:
        return None
    try:
        return GpuVramInfo(
            total_mib=int(float(parts[0])),
            used_mib=int(float(parts[1])),
            free_mib=int(float(parts[2])),
        )
    except ValueError:
        return None


def cuda_runtime_available() -> bool:
    candidates = [
        "libcudart.so.12",
        "/usr/local/cuda/lib64/libcudart.so.12",
        "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcudart.so.12",
    ]
    for lib in candidates:
        try:
            ctypes.CDLL(lib)
            return True
        except OSError:
            continue
    return False


def select_llm_model(
    device: Literal["auto", "cuda", "cpu"] = "auto",
    model_preset: str | None = None,
    vram_info: GpuVramInfo | None = None,
    margin_mib: int = VRAM_MARGIN_MIB,
) -> ModelSelection:
    probed = vram_info if vram_info is not None else (None if device == "cpu" else probe_gpu_vram())

    if model_preset is not None:
        if model_preset not in LLM_MODEL_SPECS:
            raise ValueError(
                f"unknown model preset '{model_preset}'; valid: {sorted(LLM_MODEL_SPECS)}"
            )
        spec = LLM_MODEL_SPECS[model_preset]
        if device == "cpu" or probed is None:
            return ModelSelection(
                spec=spec,
                use_gpu=False,
                n_gpu_layers=0,
                vram_info=probed,
                reason="explicit preset on CPU",
            )
        fits_gpu = (spec.estimated_vram_mib + margin_mib) <= probed.free_mib
        return ModelSelection(
            spec=spec,
            use_gpu=fits_gpu,
            n_gpu_layers=99 if fits_gpu else 0,
            vram_info=probed,
            reason=(
                f"explicit preset fits GPU ({probed.free_mib} MiB free)"
                if fits_gpu
                else f"explicit preset exceeds free VRAM ({probed.free_mib} MiB free); using CPU"
            ),
        )

    if device == "cpu" or probed is None or probed.free_mib < 1500:
        spec = LLM_MODEL_SPECS["qwen2.5-1.5b-instruct-q4_k_m"]
        reason = (
            "forced CPU device"
            if device == "cpu"
            else (
                "no NVIDIA GPU detected; CPU fallback"
                if probed is None
                else f"free VRAM {probed.free_mib} MiB < 1500 MiB; CPU fallback"
            )
        )
        return ModelSelection(
            spec=spec,
            use_gpu=False,
            n_gpu_layers=0,
            vram_info=probed,
            reason=reason,
        )

    ordered = [
        LLM_MODEL_SPECS["qwen2.5-7b-instruct-q4_k_m"],
        LLM_MODEL_SPECS["qwen2.5-3b-instruct-q4_k_m"],
        LLM_MODEL_SPECS["qwen2.5-1.5b-instruct-q4_k_m"],
    ]
    for spec in ordered:
        if probed.free_mib >= spec.min_free_vram_mib and (
            spec.estimated_vram_mib + margin_mib <= probed.free_mib
        ):
            return ModelSelection(
                spec=spec,
                use_gpu=True,
                n_gpu_layers=99,
                vram_info=probed,
                reason=(
                    f"free VRAM {probed.free_mib} MiB fits {spec.preset} "
                    f"(est. {spec.estimated_vram_mib} MiB + {margin_mib} MiB margin)"
                ),
            )

    fallback = LLM_MODEL_SPECS["qwen2.5-1.5b-instruct-q4_k_m"]
    return ModelSelection(
        spec=fallback,
        use_gpu=False,
        n_gpu_layers=0,
        vram_info=probed,
        reason=f"free VRAM {probed.free_mib} MiB below margin; CPU fallback",
    )


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            target = (dest_resolved / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise ValueError(f"unsafe tar member path: {member.name}")
        tf.extractall(dest_resolved, filter="data")


def _download_file(url: str, dest: Path, timeout_s: float = 1800.0) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    existing_bytes = tmp.stat().st_size if tmp.is_file() else 0
    headers: dict[str, str] = {}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(timeout_s, connect=30.0)) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if existing_bytes > 0 and resp.status_code == 206:
                mode = "ab"
            else:
                resp.raise_for_status()
                mode = "wb"
            with tmp.open(mode) as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
    tmp.replace(dest)

    hasher = hashlib.sha256()
    with dest.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _find_llama_server_binary(search_root: Path) -> Path | None:
    for candidate in search_root.rglob("llama-server"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _build_runtime_env(bin_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    lib_dirs = [str(bin_path.parent)]
    for cuda_dir in ("/usr/local/cuda/lib64", "/usr/local/cuda-12.8/targets/x86_64-linux/lib"):
        if Path(cuda_dir).is_dir():
            lib_dirs.append(cuda_dir)
    existing = env.get("LD_LIBRARY_PATH", "")
    if existing:
        lib_dirs.append(existing)
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
    return env


def _binary_works(bin_path: Path) -> bool:
    try:
        proc = subprocess.run(
            [str(bin_path), "--version"],
            env=_build_runtime_env(bin_path),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_llama_server_binary(
    prefer_cuda: bool = True,
    release_tag: str = DEFAULT_LLAMA_CPP_TAG,
    explicit_bin: Path | None = None,
    paths: LabPaths | None = None,
) -> tuple[Path, bool]:
    if explicit_bin is not None:
        resolved = explicit_bin.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"llama-server binary not found at {resolved}")
        return resolved, prefer_cuda

    lab_paths = paths or default_paths()
    lab_paths.ensure_dirs()

    variants: list[tuple[str, str, bool]] = []
    if prefer_cuda and cuda_runtime_available():
        variants.append(
            (
                f"llama-{release_tag}-cuda-12.8",
                f"https://github.com/ggml-org/llama.cpp/releases/download/{release_tag}/llama-{release_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                True,
            )
        )
    variants.append(
        (
            f"llama-{release_tag}-cpu",
            f"https://github.com/ggml-org/llama.cpp/releases/download/{release_tag}/llama-{release_tag}-bin-ubuntu-x64.tar.gz",
            False,
        )
    )

    last_error: Exception | None = None
    for dir_name, url, is_cuda in variants:
        target_dir = lab_paths.bin_dir / dir_name
        existing = _find_llama_server_binary(target_dir) if target_dir.is_dir() else None
        if existing is not None and _binary_works(existing):
            return existing, is_cuda

        archive_path = lab_paths.bin_dir / f"{dir_name}.tar.gz"
        try:
            sha256 = _download_file(url, archive_path)
            _safe_extract_tar_gz(archive_path, target_dir)
            try:
                archive_path.unlink()
            except OSError:
                pass
            binary = _find_llama_server_binary(target_dir)
            if binary is None:
                raise FileNotFoundError(f"llama-server not found after extracting {url}")
            binary.chmod(0o755)
            if not _binary_works(binary):
                raise RuntimeError(f"downloaded llama-server failed --version check: {binary}")

            record_manifest_entry(
                ModelManifestEntry(
                    name=dir_name,
                    kind="runtime",
                    url=url,
                    revision=release_tag,
                    license="MIT",
                    local_path=str(binary),
                    sha256=sha256,
                    extra={"cuda": is_cuda},
                ),
                manifest_path=lab_paths.manifest_path,
            )
            return binary, is_cuda
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"failed to provision llama-server binary: {last_error}")


def ensure_gguf_model(
    spec: LlmModelSpec,
    paths: LabPaths | None = None,
) -> Path:
    lab_paths = paths or default_paths()
    lab_paths.ensure_dirs()
    local_file = lab_paths.llm_models_dir / spec.filename
    download_url = f"https://huggingface.co/{spec.repo_id}/resolve/{spec.revision}/{spec.filename}"
    manifest_key = f"llm:{spec.preset}"
    existing_entry = load_manifest(lab_paths.manifest_path).get("models", {}).get(manifest_key)
    sha256: str | None = existing_entry.get("sha256") if isinstance(existing_entry, dict) else None
    if not local_file.is_file():
        sha256 = _download_file(download_url, local_file)
    elif sha256 is None:
        hasher = hashlib.sha256()
        with local_file.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                hasher.update(chunk)
        sha256 = hasher.hexdigest()

    record_manifest_entry(
        ModelManifestEntry(
            name=spec.preset,
            kind="llm",
            url=download_url,
            revision=spec.revision,
            license=spec.license,
            local_path=str(local_file),
            sha256=sha256,
            extra={
                "repo_id": spec.repo_id,
                "filename": spec.filename,
                "estimated_vram_mib": spec.estimated_vram_mib,
            },
        ),
        manifest_path=lab_paths.manifest_path,
    )
    return local_file


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class LlmEndpoint:
    base_url: str
    model_id: str
    managed: bool
    use_gpu: bool
    preset: str | None
    binary_path: Path | None = None
    model_path: Path | None = None
    vram_info: GpuVramInfo | None = None


class LlamaServerManager:
    def __init__(
        self,
        *,
        llm_url: str | None = None,
        external_model_id: str | None = None,
        llama_server_bin: Path | None = None,
        model_path: Path | None = None,
        model_preset: str | None = None,
        model_alias: str | None = None,
        mmproj_path: Path | None = None,
        device: Literal["auto", "cuda", "cpu"] = "auto",
        host: str = "127.0.0.1",
        port: int = 0,
        ctx_size: int = 4096,
        seed: int = 42,
        threads: int | None = None,
        flash_attn: bool = True,
        reasoning: Literal["on", "off", "auto"] | None = None,
        reasoning_budget: int | None = None,
        cache_type_k: str | None = None,
        cache_type_v: str | None = None,
        parallel: int | None = None,
        extra_args: list[str] | None = None,
        spec_type: str | None = None,
        draft_model_path: Path | None = None,
        startup_timeout_s: float = 120.0,
        paths: LabPaths | None = None,
    ) -> None:
        self.llm_url = llm_url
        self.external_model_id = external_model_id
        self.llama_server_bin = llama_server_bin
        self.model_path = model_path
        self.model_preset = model_preset
        self.model_alias = model_alias
        self.mmproj_path = mmproj_path
        self.device = device
        self.host = host
        self.port = port
        self.ctx_size = ctx_size
        self.seed = seed
        self.threads = threads or max(2, min(6, (os.cpu_count() or 4) // 2))
        self.flash_attn = flash_attn
        self.reasoning = reasoning
        self.reasoning_budget = reasoning_budget
        self.cache_type_k = cache_type_k
        self.cache_type_v = cache_type_v
        self.parallel = parallel
        self.extra_args = list(extra_args or [])
        self.spec_type = spec_type
        self.draft_model_path = draft_model_path
        self.startup_timeout_s = startup_timeout_s
        self.paths = paths or default_paths()

        self._proc: subprocess.Popen[str] | None = None
        self._log_file: Any = None
        self.endpoint: LlmEndpoint | None = None

    def start(self) -> LlmEndpoint:
        if self.endpoint is not None:
            return self.endpoint

        if self.llm_url:
            base_url = self.llm_url.rstrip("/")
            model_id = self.external_model_id or self._discover_external_model(base_url)
            self.endpoint = LlmEndpoint(
                base_url=base_url,
                model_id=model_id,
                managed=False,
                use_gpu=False,
                preset=None,
            )
            return self.endpoint

        if self.model_path is not None:
            gguf_path = self.model_path.resolve()
            if not gguf_path.is_file():
                raise FileNotFoundError(f"GGUF model file not found: {gguf_path}")
            if self.model_preset in LLM_MODEL_SPECS:
                selection = select_llm_model(device=self.device, model_preset=self.model_preset)
                preset_name = self.model_alias or selection.spec.preset
                want_gpu = selection.use_gpu
                want_ngl = selection.n_gpu_layers
                vram_info = selection.vram_info
            else:
                preset_name = self.model_alias or self.model_preset or gguf_path.stem
                vram_info = None if self.device == "cpu" else probe_gpu_vram()
                est_mib = gguf_path.stat().st_size // (1024 * 1024)
                if self.mmproj_path is not None and self.mmproj_path.is_file():
                    est_mib += self.mmproj_path.stat().st_size // (1024 * 1024)
                want_gpu = (
                    self.device != "cpu"
                    and vram_info is not None
                    and (est_mib + VRAM_MARGIN_MIB) <= vram_info.free_mib
                )
                want_ngl = 99 if want_gpu else 0
        else:
            selection = select_llm_model(device=self.device, model_preset=self.model_preset)
            gguf_path = ensure_gguf_model(selection.spec, paths=self.paths)
            preset_name = self.model_alias or selection.spec.preset
            want_gpu = selection.use_gpu
            want_ngl = selection.n_gpu_layers
            vram_info = selection.vram_info

        binary_path, bin_supports_cuda = ensure_llama_server_binary(
            prefer_cuda=want_gpu,
            explicit_bin=self.llama_server_bin,
            paths=self.paths,
        )
        use_gpu = want_gpu and bin_supports_cuda
        n_gpu_layers = want_ngl if use_gpu else 0

        try:
            return self._spawn_and_wait(
                binary_path=binary_path,
                gguf_path=gguf_path,
                preset=preset_name,
                use_gpu=use_gpu,
                n_gpu_layers=n_gpu_layers,
                vram_info=vram_info,
            )
        except RuntimeError:
            if not use_gpu:
                raise
            cpu_bin, _ = ensure_llama_server_binary(
                prefer_cuda=False,
                explicit_bin=self.llama_server_bin,
                paths=self.paths,
            )
            return self._spawn_and_wait(
                binary_path=cpu_bin,
                gguf_path=gguf_path,
                preset=preset_name,
                use_gpu=False,
                n_gpu_layers=0,
                vram_info=vram_info,
            )

    def _spawn_and_wait(
        self,
        *,
        binary_path: Path,
        gguf_path: Path,
        preset: str,
        use_gpu: bool,
        n_gpu_layers: int,
        vram_info: GpuVramInfo | None,
    ) -> LlmEndpoint:
        bound_port = self.port if self.port > 0 else _find_free_loopback_port()
        cmd = [
            str(binary_path),
            "--model",
            str(gguf_path),
            "--host",
            self.host,
            "--port",
            str(bound_port),
            "--jinja",
            "--ctx-size",
            str(self.ctx_size),
            "--seed",
            str(self.seed),
            "--n-gpu-layers",
            str(n_gpu_layers),
            "--threads",
            str(self.threads),
            "--alias",
            preset,
        ]
        if self.flash_attn and use_gpu:
            cmd.extend(["--flash-attn", "on"])
        if self.mmproj_path is not None:
            mmproj = self.mmproj_path.resolve()
            if not mmproj.is_file():
                raise FileNotFoundError(f"mmproj file not found: {mmproj}")
            cmd.extend(["--mmproj", str(mmproj)])
        if self.reasoning is not None:
            cmd.extend(["--reasoning", self.reasoning])
        if self.reasoning_budget is not None:
            cmd.extend(["--reasoning-budget", str(self.reasoning_budget)])
        if self.cache_type_k:
            cmd.extend(["-ctk", self.cache_type_k])
        if self.cache_type_v:
            cmd.extend(["-ctv", self.cache_type_v])
        if self.parallel is not None:
            cmd.extend(["--parallel", str(self.parallel)])
        if self.spec_type:
            cmd.extend(["--spec-type", self.spec_type])
        if self.draft_model_path is not None:
            cmd.extend(["--model-draft", str(self.draft_model_path), "--n-gpu-layers-draft", str(n_gpu_layers)])
        if self.extra_args:
            cmd.extend(self.extra_args)
        self.paths.ensure_dirs()
        log_path = self.paths.cache_dir / f"llama-server-{bound_port}.log"
        self._log_file = log_path.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            env=_build_runtime_env(binary_path),
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

        health_url = f"http://{self.host}:{bound_port}/health"
        deadline = time.monotonic() + self.startup_timeout_s
        with httpx.Client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    self.stop()
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise RuntimeError(
                        f"llama-server exited prematurely (rc={self._proc.returncode if self._proc else '?'}): {tail}"
                    )
                try:
                    resp = client.get(health_url)
                    if resp.status_code == 200:
                        self.endpoint = LlmEndpoint(
                            base_url=f"http://{self.host}:{bound_port}/v1",
                            model_id=preset,
                            managed=True,
                            use_gpu=use_gpu,
                            preset=preset,
                            binary_path=binary_path,
                            model_path=gguf_path,
                            vram_info=vram_info,
                        )
                        return self.endpoint
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)

        self.stop()
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        raise RuntimeError(
            f"llama-server did not become healthy within {self.startup_timeout_s}s: {tail}"
        )

    @staticmethod
    def _discover_external_model(base_url: str) -> str:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{base_url}/models")
            resp.raise_for_status()
            payload = resp.json()
            models = payload.get("data", [])
            if not models:
                raise RuntimeError(f"no models advertised by external endpoint {base_url}")
            return str(models[0]["id"])

    def verify_tool_call(self) -> dict[str, Any]:
        if self.endpoint is None:
            raise RuntimeError("LlamaServerManager must be started before verify_tool_call()")

        client = OpenAI(base_url=self.endpoint.base_url, api_key="specflow-local")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "weather_forecast",
                    "description": "Get the weather forecast for a city and date.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "City name"},
                            "date": {"type": "string", "description": "Date such as tomorrow"},
                        },
                        "required": ["location"],
                    },
                },
            }
        ]
        response = client.chat.completions.create(
            model=self.endpoint.model_id,
            temperature=0.0,
            seed=self.seed,
            max_tokens=128,
            messages=[
                {
                    "role": "system",
                    "content": "You are a voice assistant. Always call the appropriate tool when asked about weather.",
                },
                {
                    "role": "user",
                    "content": "What is the weather forecast in Portland tomorrow?",
                },
            ],
            tools=tools,
            tool_choice="auto",
        )
        msg = response.choices[0].message
        tool_calls = msg.tool_calls or []
        if not tool_calls:
            raise RuntimeError(
                f"expected tool call from {self.endpoint.model_id}, got text: {msg.content!r}"
            )
        first = tool_calls[0]
        parsed_args = json.loads(first.function.arguments)
        return {
            "model": self.endpoint.model_id,
            "tool_name": first.function.name,
            "arguments": parsed_args,
        }

    def verify_capabilities(self, enable_thinking: bool | None = None, max_tokens: int = 256) -> dict[str, Any]:
        if self.endpoint is None:
            raise RuntimeError("LlamaServerManager must be started before verify_capabilities()")

        client = OpenAI(base_url=self.endpoint.base_url, api_key="specflow-local")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "weather_forecast",
                    "description": "Get the weather forecast for a city and date.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "City name"},
                            "date": {"type": "string", "description": "Date such as tomorrow"},
                        },
                        "required": ["location"],
                    },
                },
            }
        ]
        extra_body: dict[str, Any] = {}
        if enable_thinking is not None:
            extra_body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are a concise voice assistant. Call tools when asked for live weather.",
            },
            {
                "role": "user",
                "content": "What is the weather in Tokyo tomorrow?",
            },
        ]

        def run_stream(msgs: list[dict[str, Any]], use_tools: bool) -> dict[str, Any]:
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_acc: dict[int, dict[str, Any]] = {}
            kwargs: dict[str, Any] = {
                "model": self.endpoint.model_id,
                "temperature": 0.0,
                "seed": self.seed,
                "max_tokens": max_tokens,
                "messages": msgs,
                "stream": True,
            }
            if use_tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            if extra_body:
                kwargs["extra_body"] = extra_body
            stream = client.chat.completions.create(**kwargs)
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta is None:
                    continue
                rc = getattr(delta, "reasoning_content", None)
                if rc:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    reasoning_parts.append(rc)
                if delta.content:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    content_parts.append(delta.content)
                if delta.tool_calls:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    for tc in delta.tool_calls:
                        idx = int(tc.index or 0)
                        entry = tool_acc.setdefault(
                            idx,
                            {"id": tc.id or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function is not None:
                            if tc.function.name:
                                entry["function"]["name"] += tc.function.name
                            if tc.function.arguments:
                                entry["function"]["arguments"] += tc.function.arguments
            total_ms = (time.perf_counter() - t0) * 1000.0
            calls = [tool_acc[i] for i in sorted(tool_acc)]
            return {
                "ttft_ms": round(ttft_ms or total_ms, 2),
                "total_ms": round(total_ms, 2),
                "content": "".join(content_parts),
                "reasoning": "".join(reasoning_parts),
                "tool_calls": calls,
            }

        cold_turn = run_stream(messages, use_tools=True)
        tool_calls = cold_turn["tool_calls"]
        continuation_ok = False
        warm_turn: dict[str, Any] | None = None
        if tool_calls:
            first_tc = tool_calls[0]
            cont_msgs = list(messages) + [
                {"role": "assistant", "content": cold_turn["content"] or None, "tool_calls": tool_calls},
                {
                    "role": "tool",
                    "tool_call_id": first_tc["id"],
                    "content": json.dumps({"location": "Tokyo", "condition": "partly_cloudy", "temperature_c": 21}),
                },
            ]
            warm_turn = run_stream(cont_msgs, use_tools=True)
            continuation_ok = "21" in warm_turn["content"] or "partly" in warm_turn["content"].lower()

        return {
            "model": self.endpoint.model_id,
            "streaming_ok": cold_turn["ttft_ms"] is not None,
            "tool_calling_ok": len(tool_calls) > 0,
            "tool_name": tool_calls[0]["function"]["name"] if tool_calls else None,
            "tool_arguments": tool_calls[0]["function"]["arguments"] if tool_calls else None,
            "continuation_ok": continuation_ok,
            "reasoning_emitted": bool(cold_turn["reasoning"] or "<think>" in cold_turn["content"]),
            "cold_ttft_ms": cold_turn["ttft_ms"],
            "cold_total_ms": cold_turn["total_ms"],
            "warm_ttft_ms": warm_turn["ttft_ms"] if warm_turn else None,
            "warm_total_ms": warm_turn["total_ms"] if warm_turn else None,
            "warm_reply_preview": (warm_turn["content"][:120] if warm_turn else ""),
        }

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
        self.endpoint = None

    def __enter__(self) -> LlmEndpoint:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    async def __aenter__(self) -> LlmEndpoint:
        return self.start()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
