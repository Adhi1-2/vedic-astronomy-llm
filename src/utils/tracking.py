"""Reproducible experiment tracking manifest utilities."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def generate_run_id(prefix: str = "vedic-lfm25") -> str:
    """Create a unique, sortable experiment run ID."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:6]
    return f"{prefix}_{ts}_{short}"


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_software_versions() -> dict[str, str]:
    """Capture versions of core ML packages when installed."""
    import platform

    versions = {"python": platform.python_version()}
    for pkg in ("torch", "transformers", "peft", "trl", "datasets", "accelerate", "safetensors", "numpy"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def write_experiment_manifest(
    output_dir: str | Path,
    run_id: str,
    config: dict[str, Any],
    hardware: dict[str, Any],
    dataset_files: list[str | Path] | None = None,
    metrics: dict[str, Any] | None = None,
    checkpoint_dir: str | None = None,
    notes: str = "",
) -> Path:
    """Write a complete JSON reproducibility manifest for a training/eval run."""
    out_path = Path(output_dir) / f"{run_id}_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_checksums: dict[str, str] = {}
    for item in dataset_files or []:
        p = Path(item)
        if p.exists() and p.is_file():
            dataset_checksums[str(p)] = sha256_file(p)

    manifest = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": collect_software_versions(),
        "hardware": hardware,
        "config": config,
        "dataset_checksums": dataset_checksums,
        "checkpoint_dir": checkpoint_dir,
        "metrics": metrics or {},
        "notes": notes,
    }
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    return out_path
