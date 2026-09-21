"""
tests/test_ablation.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Milestone 9: Ablation Study & Statistical Evaluation.

Run fast smoke tests only:
    pytest -m smoke tests/test_ablation.py -v

Full suite:
    pytest tests/test_ablation.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.ablation import compute_confidence_interval, perform_ttest, AblationStudy, AblationResult


class TestAblationEvaluation:
    @pytest.mark.unit
    def test_compute_confidence_interval(self):
        data = [0.95, 0.96, 0.94, 0.95, 0.96]
        low, high = compute_confidence_interval(data)
        assert low <= np.mean(data) <= high
        assert low > 0.90
        assert high < 1.00

    @pytest.mark.unit
    def test_perform_ttest(self):
        scores_a = [0.95, 0.96, 0.94]
        scores_b = [0.70, 0.72, 0.68]
        t_stat, p_val = perform_ttest(scores_a, scores_b)
        assert t_stat > 0.0
        assert p_val < 0.05

    @pytest.mark.smoke
    def test_ablation_study_run(self):
        rng = np.random.default_rng(42)
        X_train = rng.normal(0.0, 1.0, (100, 10)).astype(np.float32)
        y_train = np.array([0] * 80 + [1] * 20, dtype=np.int64)
        X_val = rng.normal(0.0, 1.0, (30, 10)).astype(np.float32)
        y_val = np.array([0] * 24 + [1] * 6, dtype=np.int64)
        X_test = rng.normal(0.0, 1.0, (30, 10)).astype(np.float32)
        y_test = np.array([0] * 24 + [1] * 6, dtype=np.int64)

        study = AblationStudy(X_train, y_train, X_val, y_val, X_test, y_test, seeds=[42])
        res = study.run_configuration("w/o Differential Privacy")

        assert isinstance(res, AblationResult)
        assert res.config_name == "w/o Differential Privacy"
        assert len(res.f1_scores) == 1
