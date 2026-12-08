from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from specflow_lab.config import default_paths
from specflow_lab.corpus import build_tier_manifest

ManifestTier = Literal["smoke", "dev", "intermediate", "final"]


def write_tier_manifest(
    tier: ManifestTier,
    *,
    seed: int = 42,
    output: Path | None = None,
) -> Path:
    payload = build_tier_manifest(tier, seed=seed)
    selection = "\n".join(payload["scenario_ids"]).encode("utf-8")
    payload["scenario_ids_sha256"] = hashlib.sha256(selection).hexdigest()
    path = output or (default_paths().root / "benchmarks" / "manifests" / f"{tier}-en.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if tier == "final" and path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing != serialized:
            raise FileExistsError(f"frozen final manifest already exists with different contents: {path}")
        return path
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(serialized, encoding="utf-8")
    temp.replace(path)
    return path
