from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "Cargo.toml").is_file() and (parent / "lab").is_dir():
            return parent
    return here.parents[3]


@dataclass(frozen=True)
class LabPaths:
    root: Path
    lab_dir: Path
    cache_dir: Path
    bin_dir: Path
    models_dir: Path
    stt_models_dir: Path
    tts_models_dir: Path
    llm_models_dir: Path
    audio_cache_dir: Path
    datasets_cache_dir: Path
    manifest_path: Path
    reports_dir: Path

    def ensure_dirs(self) -> None:
        for path in (
            self.cache_dir,
            self.bin_dir,
            self.models_dir,
            self.stt_models_dir,
            self.tts_models_dir,
            self.llm_models_dir,
            self.audio_cache_dir,
            self.datasets_cache_dir,
            self.reports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def default_paths(root: Path | None = None) -> LabPaths:
    base = (root or repo_root()).resolve()
    lab_dir = base / "lab"
    cache_dir = Path(os.environ.get("SPECFLOW_LAB_CACHE", str(lab_dir / ".cache"))).resolve()
    models_dir = cache_dir / "models"
    return LabPaths(
        root=base,
        lab_dir=lab_dir,
        cache_dir=cache_dir,
        bin_dir=cache_dir / "bin",
        models_dir=models_dir,
        stt_models_dir=models_dir / "stt",
        tts_models_dir=models_dir / "tts",
        llm_models_dir=models_dir / "llm",
        audio_cache_dir=cache_dir / "audio",
        datasets_cache_dir=cache_dir / "datasets",
        manifest_path=models_dir / "manifest.json",
        reports_dir=base / "benchmarks" / "reports",
    )


class ModelManifestEntry(BaseModel):
    name: str
    kind: str
    url: str
    revision: str
    license: str
    local_path: str
    sha256: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
    recorded_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def record_manifest_entry(entry: ModelManifestEntry, manifest_path: Path | None = None) -> None:
    target = manifest_path or default_paths().manifest_path
    target.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"models": {}}
    if target.is_file():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("models"), dict):
                data = loaded
        except json.JSONDecodeError:
            data = {"models": {}}
    data["models"][f"{entry.kind}:{entry.name}"] = entry.model_dump()
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)


def load_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    target = manifest_path or default_paths().manifest_path
    if not target.is_file():
        return {"models": {}}
    return json.loads(target.read_text(encoding="utf-8"))
