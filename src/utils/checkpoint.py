"""
src/utils/checkpoint.py
─────────────────────────────────────────────────────────────────────────────
Model checkpoint save / load utilities.

Each checkpoint is a single ``.pt`` file containing:
  - ``model_state_dict``  – ``torch.nn.Module.state_dict()``
  - ``optimizer_state_dict`` – optional
  - ``epoch``             – integer training epoch
  - ``metrics``           – dict of metric name → float
  - ``config_hash``       – SHA-256 of the config YAML string (reproducibility)
  - ``timestamp``         – ISO-8601 UTC save time

Usage
-----
    from src.utils.checkpoint import save_checkpoint, load_checkpoint

    save_checkpoint(
        path="results/checkpoints/lstm_vae_best.pt",
        model=model,
        optimizer=optimizer,
        epoch=42,
        metrics={"val_loss": 0.031, "val_f1": 0.951},
        config_str=yaml.dump(cfg),
    )

    checkpoint = load_checkpoint("results/checkpoints/lstm_vae_best.pt", model)
    # checkpoint["metrics"]  →  {"val_loss": 0.031, "val_f1": 0.951}
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    metrics: dict[str, float] | None = None,
    config_str: str = "",
) -> Path:
    """Persist a model checkpoint to disk.

    Parameters
    ----------
    path:
        Destination file path (will create parent directories).
    model:
        PyTorch module whose ``state_dict`` will be saved.
    optimizer:
        Optional optimizer to include in the checkpoint (allows training
        to resume from the exact same optimizer state).
    epoch:
        Current training epoch (0-indexed).
    metrics:
        Arbitrary metrics to store alongside the model.
    config_str:
        YAML/JSON string of the experiment config; its SHA-256 is stored
        so future readers can verify that the same config was used.

    Returns
    -------
    Path
        The path that was written.
    """
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics or {},
        "config_hash": hashlib.sha256(config_str.encode()).hexdigest(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(payload, save_path)
    log.info(
        "Checkpoint saved",
        extra={"path": str(save_path), "epoch": epoch, "metrics": metrics},
    )
    return save_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint from disk into ``model`` (and optionally ``optimizer``).

    Parameters
    ----------
    path:
        Path to the ``.pt`` file.
    model:
        Module that receives the loaded ``state_dict``.
    optimizer:
        Optional optimizer to restore state into.
    map_location:
        Device mapping for ``torch.load``.

    Returns
    -------
    dict
        The full checkpoint payload (epoch, metrics, config_hash, timestamp).
    """
    load_path = Path(path)
    if not load_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {load_path}")

    payload: dict[str, Any] = torch.load(load_path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    log.info(
        "Checkpoint loaded",
        extra={
            "path": str(load_path),
            "epoch": payload.get("epoch"),
            "metrics": payload.get("metrics"),
        },
    )
    return payload


def list_checkpoints(directory: str | Path) -> list[Path]:
    """Return all ``.pt`` files in ``directory``, sorted by modification time.

    Parameters
    ----------
    directory:
        Directory to scan.

    Returns
    -------
    list[Path]
        Checkpoint paths, oldest first.
    """
    d = Path(directory)
    if not d.exists():
        return []
    checkpoints = sorted(d.glob("*.pt"), key=lambda p: p.stat().st_mtime)
    return checkpoints
