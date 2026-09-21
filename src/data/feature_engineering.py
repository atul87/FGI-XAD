"""
src/data/feature_engineering.py
─────────────────────────────────────────────────────────────────────────────
Feature selection pipeline for FGI-XAD.

Two-stage approach
------------------
1. **Variance filter** — remove features with near-zero variance across the
   training set.  Constant or near-constant features carry no discriminative
   information and can cause numerical issues in downstream models.

2. **Mutual information ranking** — rank the remaining features by their
   mutual information with the training labels and keep the top-K.  Mutual
   information is computed on the training set only; the selected feature
   indices are then applied to validation/test data without re-fitting.

The ``FeatureSelector`` is stateful (like ``Preprocessor``) so that the
same feature subset is used consistently at training and inference time.

Usage
-----
    selector = FeatureSelector(
        method="variance_mutual_info",
        variance_threshold=0.01,
        top_k=60,
    )
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_val_sel   = selector.transform(X_val)
    X_test_sel  = selector.transform(X_test)

    selector.save("results/feature_list.json")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif

log = logging.getLogger(__name__)


class FeatureSelector:
    """Two-stage variance + mutual-information feature selector.

    Parameters
    ----------
    method:
        ``"variance_mutual_info"`` — variance filter then MI ranking.
        ``"none"``                 — return features unchanged (passthrough).
    variance_threshold:
        Minimum variance a feature must have to survive the first filter.
    top_k:
        Number of top mutual-information features to retain.
        ``None`` keeps all features that pass the variance filter.
    feature_names:
        Optional list of human-readable feature names corresponding to
        columns of X.  If provided, the saved JSON includes names.
    """

    def __init__(
        self,
        method: str = "variance_mutual_info",
        variance_threshold: float = 0.01,
        top_k: int | None = 60,
        feature_names: list[str] | None = None,
    ) -> None:
        self.method = method
        self.variance_threshold = variance_threshold
        self.top_k = top_k
        self.feature_names = feature_names or []

        self._selected_indices: list[int] = []
        self._selected_names: list[str] = []
        self._is_fitted: bool = False

    # ── Public API ─────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FeatureSelector":
        """Learn which features to keep from the training data.

        Parameters
        ----------
        X:
            Training feature matrix, shape ``(n_samples, n_features)``.
        y:
            Training labels, shape ``(n_samples,)``.

        Returns
        -------
        self
        """
        if self.method == "none":
            self._selected_indices = list(range(X.shape[1]))
        else:
            self._selected_indices = self._select(X, y)

        if self.feature_names:
            self._selected_names = [self.feature_names[i] for i in self._selected_indices]
        else:
            self._selected_names = [f"feature_{i}" for i in self._selected_indices]

        self._is_fitted = True
        log.info(
            "Feature selection fitted",
            extra={
                "method": self.method,
                "n_original": X.shape[1],
                "n_selected": len(self._selected_indices),
                "top_features": self._selected_names[:10],
            },
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted feature selection to a new array.

        Parameters
        ----------
        X:
            Feature matrix with the same number of columns as the array
            passed to ``fit``.

        Returns
        -------
        np.ndarray
            Reduced feature matrix.
        """
        if not self._is_fitted:
            raise RuntimeError("FeatureSelector must be fitted before transform().")
        return X[:, self._selected_indices]

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit and transform in one call."""
        return self.fit(X, y).transform(X)

    def save(self, path: str | Path) -> None:
        """Persist selected feature indices and names to JSON.

        Parameters
        ----------
        path:
            Destination file (created with parent directories).
        """
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": self.method,
            "variance_threshold": self.variance_threshold,
            "top_k": self.top_k,
            "n_selected": len(self._selected_indices),
            "selected_indices": self._selected_indices,
            "selected_names": self._selected_names,
        }
        with open(save_path, "w") as f:
            json.dump(payload, f, indent=2)
        log.info("Feature list saved", extra={"path": str(save_path)})

    @classmethod
    def load(cls, path: str | Path) -> "FeatureSelector":
        """Restore a fitted ``FeatureSelector`` from JSON.

        Parameters
        ----------
        path:
            Path produced by ``save()``.
        """
        with open(path) as f:
            payload = json.load(f)

        obj = cls(
            method=payload["method"],
            variance_threshold=payload["variance_threshold"],
            top_k=payload["top_k"],
        )
        obj._selected_indices = payload["selected_indices"]
        obj._selected_names = payload["selected_names"]
        obj._is_fitted = True
        return obj

    @property
    def selected_indices(self) -> list[int]:
        """Integer column indices of selected features."""
        return list(self._selected_indices)

    @property
    def selected_names(self) -> list[str]:
        """Names of selected features (populated if ``feature_names`` given)."""
        return list(self._selected_names)

    @property
    def n_features(self) -> int:
        """Number of selected features."""
        return len(self._selected_indices)

    # ── Private ────────────────────────────────────────────────────────────────

    def _select(self, X: np.ndarray, y: np.ndarray) -> list[int]:
        """Run variance filter → MI ranking and return selected column indices."""
        n_original = X.shape[1]

        # Stage 1: variance filter
        vt = VarianceThreshold(threshold=self.variance_threshold)
        vt.fit(X)
        var_mask = vt.get_support(indices=True)
        X_var = X[:, var_mask]
        log.debug(
            "Variance filter",
            extra={"removed": n_original - len(var_mask), "remaining": len(var_mask)},
        )

        if X_var.shape[1] == 0:
            log.warning("Variance filter removed ALL features; returning all original features.")
            return list(range(n_original))

        # Stage 2: mutual information ranking
        mi_scores = mutual_info_classif(X_var, y, random_state=42)
        ranked = np.argsort(mi_scores)[::-1]  # descending

        top_k = self.top_k if self.top_k is not None else len(ranked)
        top_k = min(top_k, len(ranked))
        top_local_indices = ranked[:top_k]

        # Map back to original column indices
        original_indices = [int(var_mask[i]) for i in top_local_indices]
        return sorted(original_indices)  # sorted for reproducible ordering
