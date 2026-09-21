"""
tests/test_xai.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Milestone 6: SHAP Explainability.

Run fast smoke tests only:
    pytest -m smoke tests/test_xai.py -v

Full suite:
    pytest tests/test_xai.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from src.xai.shap_explainer import SHAPExplainer


@pytest.fixture(scope="module")
def xai_dataset():
    """Synthetic dataset with known linear feature importance."""
    rng = np.random.default_rng(42)
    n_samples, n_features = 60, 10
    X_bg = rng.normal(0.0, 1.0, (n_samples, n_features)).astype(np.float32)
    X_eval = rng.normal(1.0, 1.0, (20, n_features)).astype(np.float32)

    # Simple quadratic prediction function
    def predict_fn(X: np.ndarray) -> np.ndarray:
        # Feature 0 has largest weight (10.0), Feature 1 has second largest (5.0)
        weights = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
        return (X @ weights) ** 2

    feature_names = [f"feat_{i}" for i in range(n_features)]
    return predict_fn, X_bg, X_eval, feature_names


class TestSHAPExplainer:
    @pytest.mark.unit
    def test_explainer_initialization(self, xai_dataset):
        predict_fn, X_bg, _, feature_names = xai_dataset
        explainer = SHAPExplainer(
            predict_fn=predict_fn,
            background_data=X_bg,
            feature_names=feature_names,
            n_background_samples=20,
        )
        assert len(explainer.background) == 20
        assert explainer.feature_names == feature_names

    @pytest.mark.smoke
    def test_explain_instance(self, xai_dataset):
        predict_fn, X_bg, X_eval, feature_names = xai_dataset
        explainer = SHAPExplainer(
            predict_fn=predict_fn,
            background_data=X_bg,
            feature_names=feature_names,
            n_background_samples=15,
        )

        res = explainer.explain_instance(X_eval[0], top_k=3)
        assert "shap_values" in res
        assert "top_features" in res
        assert "top_k_indices" in res
        assert len(res["top_features"]) == 3
        assert res["shap_values"].shape == (10,)

    @pytest.mark.smoke
    def test_generate_drl_state_features(self, xai_dataset):
        predict_fn, X_bg, X_eval, feature_names = xai_dataset
        explainer = SHAPExplainer(
            predict_fn=predict_fn,
            background_data=X_bg,
            feature_names=feature_names,
            n_background_samples=15,
        )

        drl_vec = explainer.generate_drl_state_features(X_eval[0], top_k=5)
        assert isinstance(drl_vec, np.ndarray)
        assert drl_vec.shape == (10,)
        # Check normalized (unit vector length or 0)
        norm = np.linalg.norm(drl_vec)
        assert pytest.approx(norm, abs=1e-4) == 1.0 or pytest.approx(norm, abs=1e-4) == 0.0

    @pytest.mark.smoke
    def test_explain_dataset_rankings(self, xai_dataset):
        predict_fn, X_bg, X_eval, feature_names = xai_dataset
        explainer = SHAPExplainer(
            predict_fn=predict_fn,
            background_data=X_bg,
            feature_names=feature_names,
            n_background_samples=15,
        )

        shap_vals, rankings = explainer.explain_dataset(X_eval[:10], max_samples=10)
        assert shap_vals.shape == (10, 10)
        assert len(rankings) == 10
        # Check top ranked feature is feat_0 or feat_1 given our synthetic weights
        top_feat_name = rankings[0][0]
        assert top_feat_name in ["feat_0", "feat_1"]
