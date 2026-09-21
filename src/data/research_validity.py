"""Research-validity manifests and invariants for real-data experiments."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


class ResearchValidityError(RuntimeError):
    """Raised when an experiment violates a non-negotiable validity boundary."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_snapshot() -> dict[str, str]:
    packages: dict[str, str] = {}
    for name in ("torch", "flwr", "opacus", "shap", "numpy", "pandas", "sklearn"):
        try:
            module = __import__(name)
            packages[name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            packages[name] = "not-installed"
    return {"python_version": sys.version, "platform": platform.platform(), **packages}


def git_commit(project_root: str | Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def build_run_manifest(
    *, dataset: str, seed: int, split_protocol: str, raw_files: list[Path],
    feature_list: list[str], filtering_counts: dict[str, int], config: dict[str, Any],
    project_root: str | Path,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "dataset_version": "local-raw-files",
        "created_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "split_protocol": split_protocol,
        "checksums": {p.name: sha256_file(p) for p in raw_files},
        "feature_list": feature_list,
        "filtering_counts": filtering_counts,
        "config": config,
        "git_commit": git_commit(project_root),
        "environment": environment_snapshot(),
    }


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def validate_research_gate(
    *, dataset: str, split_manifest: dict[str, Any], threshold_provenance: dict[str, Any] | None = None,
    client_train_indices: list[np.ndarray] | None = None,
) -> None:
    """Fail closed before a run can be reported as a real research result."""
    failures: list[str] = []
    if dataset.lower() == "synthetic":
        failures.append("synthetic data cannot produce a final research result")
    if not split_manifest.get("groups_disjoint", False):
        failures.append("split groups are not disjoint")
    if not split_manifest.get("indices_disjoint", False):
        failures.append("split row indices are not disjoint")
    if threshold_provenance and threshold_provenance.get("split") != "validation":
        failures.append("threshold was not calibrated on validation data")
    if client_train_indices is not None:
        server_indices = set(split_manifest.get("server_test_indices", []))
        if any(server_indices.intersection(map(int, indices)) for indices in client_train_indices):
            failures.append("server test rows were assigned to a client")
    if failures:
        raise ResearchValidityError("RESEARCH RUN INVALID: " + "; ".join(failures))
