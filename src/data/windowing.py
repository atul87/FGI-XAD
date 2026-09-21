"""
src/data/windowing.py
─────────────────────────────────────────────────────────────────────────────
Temporal sliding window construction for time-series anomaly detection.

Converts 2D tabular network flow records (n_samples, n_features) into
3D temporal sequence tensors (n_windows, seq_len, n_features) for the
LSTM-VAE detector.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np

log = logging.getLogger(__name__)


def create_sliding_windows(
    X: np.ndarray,
    y: np.ndarray | None = None,
    seq_len: int = 10,
    stride: int = 1,
    label_mode: Literal["last", "any", "majority"] = "last",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convert (n_samples, n_features) into (n_windows, seq_len, n_features).

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape (n_samples, n_features).
    y : np.ndarray | None
        Optional target labels, shape (n_samples,).
    seq_len : int
        Number of consecutive timesteps in each window. Default 10.
    stride : int
        Step size between consecutive windows. Default 1.
    label_mode : "last" | "any" | "majority"
        How to assign a single binary label to each window:
        - "last": label of the final timestep in the window (standard for forecasting/filtering)
        - "any": 1 if any timestep in the window is an anomaly (conservative intrusion detection)
        - "majority": 1 if majority of timesteps in the window are anomalies

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None]
        X_windows: shape (n_windows, seq_len, n_features)
        y_windows: shape (n_windows,) or None if y was None
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    n_samples, n_features = X.shape
    if n_samples < seq_len:
        raise ValueError(
            f"n_samples ({n_samples}) must be >= seq_len ({seq_len}) to construct windows"
        )

    num_windows = (n_samples - seq_len) // stride + 1

    # Efficient strided or array indexing construction
    windows = np.empty((num_windows, seq_len, n_features), dtype=X.dtype)
    for i in range(num_windows):
        start = i * stride
        windows[i] = X[start : start + seq_len]

    if y is None:
        return windows, None

    y_arr = np.asarray(y)
    y_windows = np.empty(num_windows, dtype=y_arr.dtype)

    for i in range(num_windows):
        start = i * stride
        window_y = y_arr[start : start + seq_len]
        if label_mode == "last":
            y_windows[i] = window_y[-1]
        elif label_mode == "any":
            y_windows[i] = 1 if np.any(window_y == 1) else 0
        elif label_mode == "majority":
            y_windows[i] = 1 if np.mean(window_y == 1) >= 0.5 else 0
        else:
            raise ValueError(f"Unknown label_mode: {label_mode}")

    return windows, y_windows


def create_non_overlapping_temporal_splits(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seq_len: int = 10,
    stride: int = 1,
    label_mode: Literal["last", "any", "majority"] = "last",
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Create temporal train/val/test splits without boundary overlap.

    Slices the raw chronological data into disjoint time partitions first,
    then applies sliding window construction within each partition independently.
    This guarantees 0% data leakage across split boundaries.

    Returns
    -------
    (X_train_win, y_train_win), (X_val_win, y_val_win), (X_test_win, y_test_win)
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0):
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")

    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    X_train_raw, y_train_raw = X[:n_train], y[:n_train]
    X_val_raw, y_val_raw = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test_raw, y_test_raw = X[n_train + n_val :], y[n_train + n_val :]

    X_tr_w, y_tr_w = create_sliding_windows(X_train_raw, y_train_raw, seq_len=seq_len, stride=stride, label_mode=label_mode)
    X_va_w, y_va_w = create_sliding_windows(X_val_raw, y_val_raw, seq_len=seq_len, stride=stride, label_mode=label_mode)
    X_te_w, y_te_w = create_sliding_windows(X_test_raw, y_test_raw, seq_len=seq_len, stride=stride, label_mode=label_mode)

    log.info(
        f"Constructed temporal windows (seq_len={seq_len}, stride={stride}): "
        f"train={X_tr_w.shape}, val={X_va_w.shape}, test={X_te_w.shape}"
    )

    return (X_tr_w, y_tr_w), (X_va_w, y_va_w), (X_te_w, y_te_w)
