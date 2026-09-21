"""
src/xai/shap_explainer.py
─────────────────────────────────────────────────────────────────────────────
SHAP Explainability Pipeline for FGI-XAD.

Computes feature attributions for anomaly detection models (LSTM-VAE) and
baseline classifiers.

Central contribution:
Translates anomaly scores into structured XAI feature attribution vectors
that feed directly into the DRL agent's state space for autonomous defense.

Features:
- Kernel / Permutation / Linear SHAP explainer wrapper
- Background summary dataset sampling for fast explanation
- Top-K anomalous feature extraction per sample
- Global feature importance ranking
- Summary, bar, and waterfall plot generation & saving
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = logging.getLogger(__name__)


class SHAPExplainer:
    """SHAP Explainer for FGI-XAD models.

    Parameters
    ----------
    predict_fn : Callable[[np.ndarray], np.ndarray]
        Prediction function mapping X (n, features) → 1D anomaly scores or probabilities.
    background_data : np.ndarray
        Reference background data (e.g., normal training samples) used to estimate expectations.
    feature_names : list[str] | None
        Human-readable feature names.
    n_background_samples : int
        Number of background samples to keep (via shap.sample / k-means).
    """

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        background_data: np.ndarray,
        feature_names: list[str] | None = None,
        n_background_samples: int = 50,
    ) -> None:
        self.predict_fn = predict_fn
        self.feature_names = (
            feature_names
            if feature_names is not None
            else [f"feature_{i}" for i in range(background_data.shape[1])]
        )

        # Subsample background data to keep explanation computation fast
        if len(background_data) > n_background_samples:
            self.background = shap.sample(background_data, n_background_samples)
        else:
            self.background = background_data

        # Initialize KernelExplainer for model-agnostic anomaly score explanations
        self.explainer = shap.KernelExplainer(self.predict_fn, self.background)

    def explain_instance(self, x: np.ndarray, top_k: int = 5) -> dict[str, Any]:
        """Explain a single anomalous instance.

        Parameters
        ----------
        x : np.ndarray
            Single sample feature vector of shape ``(n_features,)`` or ``(1, n_features)``.
        top_k : int
            Number of top driving features to extract.

        Returns
        -------
        dict with keys:
            shap_values: np.ndarray (n_features,)
            top_features: list of (feature_name, shap_value)
            top_k_indices: list[int]
        """
        x_2d = x.reshape(1, -1) if x.ndim == 1 else x
        shap_vals = self.explainer.shap_values(x_2d, l1_reg="num_features(10)", silent=True)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        shap_vector = shap_vals.flatten()

        # Sort features by absolute contribution magnitude
        abs_indices = np.argsort(np.abs(shap_vector))[::-1]
        top_indices = abs_indices[:top_k].tolist()

        top_features = [
            (self.feature_names[i], float(shap_vector[i])) for i in top_indices
        ]

        return {
            "shap_values": shap_vector,
            "top_features": top_features,
            "top_k_indices": top_indices,
            "base_value": float(self.explainer.expected_value),
        }

    def explain_dataset(
        self, X: np.ndarray, max_samples: int = 100
    ) -> tuple[np.ndarray, list[tuple[str, float]]]:
        """Explain a batch of anomalous samples and compute global importance.

        Parameters
        ----------
        X : np.ndarray
            Dataset to explain, shape ``(n_samples, n_features)``.
        max_samples : int
            Maximum samples to explain.

        Returns
        -------
        tuple: (shap_values_matrix, global_feature_importance_list)
        """
        if len(X) > max_samples:
            X_eval = X[:max_samples]
        else:
            X_eval = X

        log.info(f"Computing SHAP values for {len(X_eval)} samples")
        shap_vals = self.explainer.shap_values(X_eval, silent=True)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]

        # Compute mean absolute SHAP value per feature
        global_importance = np.mean(np.abs(shap_vals), axis=0)
        sorted_indices = np.argsort(global_importance)[::-1]

        rankings = [
            (self.feature_names[i], float(global_importance[i])) for i in sorted_indices
        ]

        return shap_vals, rankings

    def generate_drl_state_features(self, x: np.ndarray, top_k: int = 5) -> np.ndarray:
        """Extract normalized XAI feature attribution state vector for DRL agent.

        Provides the bridge between XAI (SHAP) and DRL (Milestone 7).

        Parameters
        ----------
        x : np.ndarray
            Anomalous sample feature vector (n_features,).
        top_k : int
            Number of top features to include.

        Returns
        -------
        np.ndarray
            Normalized feature attribution vector suitable for Gymnasium environment state space.
        """
        exp = self.explain_instance(x, top_k=top_k)
        shap_vals = exp["shap_values"]
        norm = np.linalg.norm(shap_vals)
        if norm > 1e-8:
            return shap_vals / norm
        return shap_vals

    def plot_summary(
        self,
        X: np.ndarray,
        save_path: str | Path | None = None,
        max_display: int = 15,
    ) -> None:
        """Generate and save SHAP summary plot."""
        shap_vals, _ = self.explain_dataset(X)
        fig, ax = plt.subplots(figsize=(8, 6))
        shap.summary_plot(
            shap_vals,
            X[: len(shap_vals)],
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
        )
        plt.tight_layout()
        if save_path:
            sp = Path(save_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(sp, dpi=150, bbox_inches="tight")
            log.info("SHAP summary plot saved", extra={"path": str(sp)})
        plt.close(fig)
