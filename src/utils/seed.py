"""
src/utils/seed.py
─────────────────────────────────────────────────────────────────────────────
Global reproducibility seed setter.

Sets seeds for:
  - Python built-in ``random``
  - NumPy
  - PyTorch (CPU and all CUDA devices)
  - PYTHONHASHSEED environment variable

Call ``set_seed(seed)`` once at the very start of any training or evaluation
script, before any data loading or model construction.
"""

from __future__ import annotations

import os
import random
import logging

import numpy as np
import torch

log = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Globally fix all random seeds for reproducibility.

    Parameters
    ----------
    seed:
        Integer seed value.  The same seed must be used across all
        restarts to reproduce a given experiment run.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Deterministic CUDA ops (may reduce performance slightly)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    log.info("Global seed set", extra={"seed": seed})


def get_device(preference: str = "auto") -> torch.device:
    """Return the best available ``torch.device``.

    Parameters
    ----------
    preference:
        One of ``"auto"``, ``"cuda"``, ``"mps"``, ``"cpu"``.
        ``"auto"`` selects ``cuda`` > ``mps`` > ``cpu``.

    Returns
    -------
    torch.device
    """
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if preference == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        return torch.device("mps")
    if preference == "cpu":
        return torch.device("cpu")
    # "auto"
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    log.info("Auto-selected device", extra={"device": str(device)})
    return device
