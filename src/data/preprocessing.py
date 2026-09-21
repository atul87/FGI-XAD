"""
src/data/preprocessing.py
─────────────────────────────────────────────────────────────────────────────
Data cleaning, label encoding, and train-safe normalisation.

Design principles
-----------------
* The ``Preprocessor`` is **stateful**: it learns statistics (medians, scaler
  parameters, label mappings) from the *training split only*, then applies
  the same transformations to validation and test data.
* No information from the validation or test set ever influences fitting.
* All fit statistics are serialisable so that the same object can be used
  at inference time without re-fitting.

Pipeline order
--------------
    raw DataFrame
        ↓
    drop_columns()          — remove ID / timestamp columns
        ↓
    drop_duplicates()       — exact-row deduplication
        ↓
    handle_inf_nan()        — replace ±Inf → NaN, impute NaN
        ↓
    encode_labels()         — string labels → integer codes
        ↓
    train/val/test split    — stratified, leakage-free
        ↓
    fit_scaler()            — StandardScaler fitted on X_train only
        ↓
    transform()             — apply scaler to X_train, X_val, X_test
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

log = logging.getLogger(__name__)

_SCALER_MAP: dict[str, type] = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}
_PROVENANCE_COLUMNS = {"__source_file", "__source_day", "__original_row_id"}


class Preprocessor:
    """Stateful preprocessing pipeline for network intrusion datasets.

    Parameters
    ----------
    label_column:
        Name of the column containing string traffic labels.
    benign_label:
        String value that denotes normal/benign traffic.
    label_mode:
        ``"binary"``     — benign=0, everything else=1.
        ``"multiclass"`` — each unique label gets a distinct integer code.
    drop_columns:
        Column names to remove before any processing.
    handle_inf:
        If ``True``, replace ``±np.inf`` with ``np.nan`` before imputation.
    handle_nan:
        Imputation strategy: ``"median"`` | ``"mean"`` | ``"drop"``.
    scaler:
        Normalisation method: ``"standard"`` | ``"minmax"`` | ``"robust"``.
    """

    def __init__(
        self,
        label_column: str = "Label",
        benign_label: str = "BENIGN",
        label_mode: str = "binary",
        drop_columns: list[str] | None = None,
        handle_inf: bool = True,
        handle_nan: str = "median",
        scaler: str = "standard",
    ) -> None:
        self.label_column = label_column
        self.benign_label = benign_label
        self.label_mode = label_mode
        self.drop_columns = drop_columns or []
        self.handle_inf = handle_inf
        self.handle_nan = handle_nan
        self.scaler_name = scaler

        # Learned state (populated during fit)
        self._label_map: dict[str, int] = {}
        self._imputation_values: dict[str, float] = {}
        self._scaler: StandardScaler | MinMaxScaler | RobustScaler | None = None
        self._feature_names: list[str] = []
        self._is_fitted: bool = False
        self.last_split_manifest: dict[str, Any] = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def fit_transform(
        self,
        df: pd.DataFrame,
        val_size: float = 0.15,
        test_size: float = 0.15,
        stratify: bool = True,
        seed: int = 42,
        split_protocol: str = "random_stratified",
        group_column: str = "__source_day",
    ) -> tuple[
        np.ndarray, np.ndarray,   # X_train, y_train
        np.ndarray, np.ndarray,   # X_val,   y_val
        np.ndarray, np.ndarray,   # X_test,  y_test
    ]:
        """Clean, split, fit on train, and transform all three splits.

        Parameters
        ----------
        df:
            Raw merged DataFrame from a loader.
        val_size:
            Fraction of total data to use as validation set.
        test_size:
            Fraction of total data to use as test set.
        stratify:
            If ``True``, split preserves label proportions.
        seed:
            Random seed for the split.

        Returns
        -------
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test) as
        ``np.ndarray`` arrays.
        """
        # Step 1: clean
        df = self._clean(df)

        # Step 2: separate features and labels
        y_series = df[self.label_column].copy()
        provenance = df[[c for c in _PROVENANCE_COLUMNS if c in df.columns]].copy()
        X_df = df.drop(columns=[self.label_column, *[c for c in _PROVENANCE_COLUMNS if c in df.columns]])
        self._feature_names = list(X_df.columns)

        # Step 3: encode labels (learn mapping from full dataset — only the
        # mapping, not any statistics that affect features)
        y = self._encode_labels(y_series)

        # Step 4: train / val / test split. Group-held-out is the primary
        # research protocol; random stratification is retained for literature comparison.
        X_np = X_df.to_numpy(dtype=np.float32)
        all_indices = np.arange(len(df))
        if split_protocol == "group_held_out":
            if group_column not in provenance.columns:
                raise ValueError(f"Group protocol requires provenance column {group_column!r}.")
            groups = provenance[group_column].astype(str).to_numpy()
            if len(np.unique(groups)) < 3:
                raise ValueError("Group protocol requires at least three distinct source groups.")
            first = GroupShuffleSplit(n_splits=1, test_size=val_size + test_size, random_state=seed)
            train_idx, temp_idx = next(first.split(X_np, y, groups))
            second = GroupShuffleSplit(n_splits=1, test_size=test_size / (val_size + test_size), random_state=seed)
            val_rel, test_rel = next(second.split(X_np[temp_idx], y[temp_idx], groups[temp_idx]))
            val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]
        elif split_protocol == "random_stratified":
            train_idx, temp_idx = train_test_split(
                all_indices, test_size=val_size + test_size,
                stratify=y if stratify else None, random_state=seed,
            )
            val_idx, test_idx = train_test_split(
                temp_idx, test_size=test_size / (val_size + test_size),
                stratify=y[temp_idx] if stratify else None, random_state=seed,
            )
        else:
            raise ValueError("split_protocol must be 'random_stratified' or 'group_held_out'")
        X_train, y_train = X_np[train_idx], y[train_idx]
        X_val, y_val = X_np[val_idx], y[val_idx]
        X_test, y_test = X_np[test_idx], y[test_idx]
        train_groups = sorted(provenance.iloc[train_idx][group_column].astype(str).unique()) if group_column in provenance else []
        val_groups = sorted(provenance.iloc[val_idx][group_column].astype(str).unique()) if group_column in provenance else []
        test_groups = sorted(provenance.iloc[test_idx][group_column].astype(str).unique()) if group_column in provenance else []
        self.last_split_manifest = {
            "protocol": split_protocol, "seed": seed, "group_column": group_column,
            "train_indices": train_idx.tolist(), "validation_indices": val_idx.tolist(), "server_test_indices": test_idx.tolist(),
            "train_groups": train_groups, "validation_groups": val_groups, "server_test_groups": test_groups,
            "indices_disjoint": not (set(train_idx) & set(val_idx) or set(train_idx) & set(test_idx) or set(val_idx) & set(test_idx)),
            "groups_disjoint": split_protocol != "group_held_out" or not (set(train_groups) & set(val_groups) or set(train_groups) & set(test_groups) or set(val_groups) & set(test_groups)),
        }

        log.info(
            "Train/val/test split",
            extra={
                "train": len(X_train),
                "val": len(X_val),
                "test": len(X_test),
                "train_attack_rate": float(y_train.mean()),
            },
        )

        # Step 5: impute on train, apply to all (handles NaN introduced by
        # handle_inf step or missing values in raw data)
        X_train = self._fit_impute(X_train)
        X_val = self._apply_impute(X_val)
        X_test = self._apply_impute(X_test)

        # Step 6: fit scaler on X_train only, transform all three
        X_train, X_val, X_test = self._fit_scale(X_train, X_val, X_test)

        self._is_fitted = True
        return X_train, y_train, X_val, y_val, X_test, y_test

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Apply the fitted scaler to new data (inference / deployment).

        Parameters
        ----------
        X:
            Feature array or DataFrame with the same features as training data.

        Returns
        -------
        np.ndarray
            Scaled feature array.
        """
        if not self._is_fitted or self._scaler is None:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")

        if isinstance(X, pd.DataFrame):
            if self.label_column in X.columns:
                X_df = X.drop(columns=[self.label_column])
            else:
                X_df = X
            X_np = X_df.to_numpy(dtype=np.float32)
        else:
            X_np = X.astype(np.float32)

        X_imp = self._apply_impute(X_np)
        return self._scaler.transform(X_imp).astype(np.float32)

    def save_state(self, path: str | Path) -> None:
        """Serialise learned statistics to a JSON file.

        Parameters
        ----------
        path:
            Destination JSON path.
        """
        import pickle
        import base64

        scaler_bytes = pickle.dumps(self._scaler) if self._scaler else None
        state = {
            "label_map": self._label_map,
            "imputation_values": self._imputation_values,
            "feature_names": self._feature_names,
            "scaler_name": self.scaler_name,
            "scaler_pkl_b64": base64.b64encode(scaler_bytes).decode() if scaler_bytes else None,
            "label_column": self.label_column,
            "benign_label": self.benign_label,
            "label_mode": self.label_mode,
        }
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(state, f, indent=2)
        log.info("Preprocessor state saved", extra={"path": str(save_path)})

    @classmethod
    def load_state(cls, path: str | Path) -> "Preprocessor":
        """Restore a fitted ``Preprocessor`` from disk.

        Parameters
        ----------
        path:
            Path to the JSON file written by ``save_state``.

        Returns
        -------
        Preprocessor
        """
        import pickle
        import base64

        with open(path) as f:
            state = json.load(f)

        obj = cls(
            label_column=state["label_column"],
            benign_label=state["benign_label"],
            label_mode=state["label_mode"],
            scaler=state["scaler_name"],
        )
        obj._label_map = state["label_map"]
        obj._imputation_values = state["imputation_values"]
        obj._feature_names = state["feature_names"]
        if state["scaler_pkl_b64"]:
            scaler_bytes = base64.b64decode(state["scaler_pkl_b64"].encode())
            obj._scaler = pickle.loads(scaler_bytes)  # noqa: S301
        obj._is_fitted = True
        return obj

    @property
    def feature_names(self) -> list[str]:
        """Feature names after cleaning (pre-selection)."""
        return list(self._feature_names)

    @property
    def label_map(self) -> dict[str, int]:
        """Mapping from raw label strings to integer codes."""
        return dict(self._label_map)

    # ── Private helpers ────────────────────────────────────────────────────────

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop specified columns, remove duplicates, handle Inf/NaN."""
        # Drop configured columns (silently skip if not present)
        cols_to_drop = [c for c in self.drop_columns if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            log.debug("Dropped columns", extra={"dropped": cols_to_drop})

        # Remove exact duplicates
        n_before = len(df)
        df = df.drop_duplicates()
        n_dropped = n_before - len(df)
        if n_dropped:
            log.info("Dropped duplicate rows", extra={"count": n_dropped})

        # Replace ±Inf with NaN so that imputation handles them uniformly
        if self.handle_inf:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            n_inf = np.isinf(df[numeric_cols].to_numpy()).sum()
            if n_inf:
                df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
                log.info("Replaced Inf with NaN", extra={"count": int(n_inf)})

        return df

    def _encode_labels(self, y: pd.Series) -> np.ndarray:
        """Convert string labels to integer codes.

        Populates ``self._label_map``.
        """
        if self.label_mode == "binary":
            self._label_map = {self.benign_label: 0}
            encoded = (y != self.benign_label).astype(np.int64).to_numpy()
            # Map for reference
            for lbl in y.unique():
                if lbl != self.benign_label:
                    self._label_map[lbl] = 1
        elif self.label_mode == "multiclass":
            unique_labels = sorted(y.unique())
            self._label_map = {lbl: idx for idx, lbl in enumerate(unique_labels)}
            encoded = y.map(self._label_map).to_numpy(dtype=np.int64)
        else:
            raise ValueError(f"Unknown label_mode: {self.label_mode!r}")

        log.info(
            "Labels encoded",
            extra={
                "mode": self.label_mode,
                "unique_codes": int(np.unique(encoded).size),
                "attack_rate": float((encoded != 0).mean()),
            },
        )
        return encoded

    def _fit_impute(self, X: np.ndarray) -> np.ndarray:
        """Compute imputation values from ``X`` and apply."""
        if self.handle_nan == "drop":
            # Cannot drop here without aligning labels; handled upstream
            log.warning("NaN drop strategy not supported after splitting; using median.")
            strategy = "median"
        else:
            strategy = self.handle_nan

        n_nan = np.isnan(X).sum()
        if n_nan == 0:
            # Nothing to impute; store zeros so transform is a no-op
            self._imputation_values = {str(i): 0.0 for i in range(X.shape[1])}
            return X

        for col_idx in range(X.shape[1]):
            col = X[:, col_idx]
            valid = col[~np.isnan(col)]
            if len(valid) == 0:
                imp_val = 0.0
            elif strategy == "median":
                imp_val = float(np.median(valid))
            else:  # mean
                imp_val = float(np.mean(valid))
            self._imputation_values[str(col_idx)] = imp_val
            X[:, col_idx] = np.where(np.isnan(col), imp_val, col)

        log.info("Imputation fitted and applied", extra={"nan_count": int(n_nan), "strategy": strategy})
        return X

    def _apply_impute(self, X: np.ndarray) -> np.ndarray:
        """Apply pre-fitted imputation values."""
        if not self._imputation_values:
            return X
        X = X.copy()
        for col_idx in range(X.shape[1]):
            imp_val = self._imputation_values.get(str(col_idx), 0.0)
            mask = np.isnan(X[:, col_idx])
            X[mask, col_idx] = imp_val
        return X

    def _fit_scale(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        X_test: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit scaler on X_train; transform all three splits."""
        ScalerClass = _SCALER_MAP.get(self.scaler_name, StandardScaler)
        self._scaler = ScalerClass()
        X_train = self._scaler.fit_transform(X_train).astype(np.float32)
        X_val = self._scaler.transform(X_val).astype(np.float32)
        X_test = self._scaler.transform(X_test).astype(np.float32)
        log.info("Scaler fitted on training data", extra={"scaler": self.scaler_name})
        return X_train, X_val, X_test
