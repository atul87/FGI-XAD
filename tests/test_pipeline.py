"""
tests/test_pipeline.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Milestone 8: Full Pipeline Integration.

Run fast smoke tests only:
    pytest -m smoke tests/test_pipeline.py -v

Full suite:
    pytest tests/test_pipeline.py -v
"""

from __future__ import annotations

import pytest

from src.data.loaders import SyntheticLoader
from src.pipeline import FGIXADPipeline, PipelinePrediction


class TestFGIXADPipeline:
    @pytest.mark.smoke
    def test_full_pipeline_fit_and_predict(self):
        df = SyntheticLoader(n_samples=300, seed=42).load()

        pipeline = FGIXADPipeline(
            num_clients=2,
            fl_rounds=2,
            dp_noise_multiplier=0.0,
            top_k_features=10,
            device="cpu",
        )

        pipeline.fit(df, seed=42)
        assert pipeline.is_fitted
        assert pipeline.model is not None
        assert pipeline.explainer is not None
        assert pipeline.drl_agent is not None

        preds = pipeline.predict_sample(df.iloc[:5])
        assert len(preds) == 5
        assert all(isinstance(p, PipelinePrediction) for p in preds)
        assert isinstance(preds[0].is_anomaly, bool)
        assert isinstance(preds[0].anomaly_score, float)
        assert isinstance(preds[0].recommended_action, str)
