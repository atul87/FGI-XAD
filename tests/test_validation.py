"""
tests/test_validation.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Phase 11: Scientific Research Validation Module (v2).

Run fast smoke tests only:
    pytest -m smoke tests/test_validation.py -v

Full suite:
    pytest tests/test_validation.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import Preprocessor
from src.evaluation.validation import (
    audit_data_leakage,
    compute_bootstrap_ci95,
    evaluate_lofo_zero_day_generalization,
    stress_test_drl_agent,
    generate_paper_comparison,
    AuditReport,
    LOAFOZeroDayReport,
    RuleBasedAgent,
)


class TestResearchValidation:
    @pytest.mark.smoke
    def test_audit_data_leakage(self):
        rng = np.random.default_rng(42)
        df = pd.DataFrame(rng.normal(0, 1, (50, 5)), columns=[f"f{i}" for i in range(5)])
        df["Label"] = ["BENIGN"] * 40 + ["ATTACK"] * 10

        prep = Preprocessor(label_column="Label", benign_label="BENIGN")
        X_tr, _, _, _, X_te, _ = prep.fit_transform(df, seed=42)

        audit = audit_data_leakage(df, X_tr, X_te, prep, calibrated_threshold=1.6788)

        assert isinstance(audit, AuditReport)
        assert audit.train_test_overlap_count == 0
        assert audit.scaler_train_only is True
        assert audit.is_clean is True

    @pytest.mark.unit
    def test_compute_bootstrap_ci95(self):
        values = [0.95, 0.96, 0.94, 0.95, 0.96]
        low, high = compute_bootstrap_ci95(values, n_bootstraps=500)
        assert 0.0 <= low <= np.mean(values) <= high <= 1.0
        assert low >= 0.90
        assert high <= 1.00

    @pytest.mark.smoke
    def test_lofo_zero_day_generalization(self):
        rng = np.random.default_rng(42)
        X_data = rng.normal(0, 1, (40, 5)).astype(np.float32)
        y_labels = np.array([0] * 30 + [1] * 10, dtype=np.int64)
        families = np.array(["BENIGN"] * 30 + ["PortScan"] * 5 + ["DoS"] * 5)

        report = evaluate_lofo_zero_day_generalization(
            X_data, y_labels, attack_family_labels=families
        )

        assert isinstance(report, LOAFOZeroDayReport)
        assert len(report.rotations) == 2
        assert 0.0 <= report.mean_unseen_f1 <= 1.0
        assert 0.0 <= report.f1_ci95[0] <= report.f1_ci95[1] <= 1.0

    @pytest.mark.smoke
    def test_stress_test_drl_agent(self):
        rng = np.random.default_rng(42)
        X_data = rng.normal(0, 1, (20, 5)).astype(np.float32)
        y_labels = np.array([0] * 15 + [1] * 5, dtype=np.int64)
        scores = np.random.uniform(0.1, 4.0, size=20)
        shap_vecs = np.random.normal(0, 0.1, size=(20, 5))

        reports = stress_test_drl_agent(
            X_data=X_data,
            y_labels=y_labels,
            anomaly_scores=scores,
            threshold=1.67,
            shap_vectors=shap_vecs,
            attack_percentages=[0.2, 0.8],
        )

        assert len(reports) >= 2
        assert any(r.policy_name == "Rule-Based SOC Policy" for r in reports)
        assert any(r.policy_name == "DQN Defensive Agent" for r in reports)
        assert any(r.policy_name == "PPO Defensive Agent" for r in reports)

    @pytest.mark.unit
    def test_rule_based_agent(self):
        agent = RuleBasedAgent(threshold=1.6788)
        act_pass = agent.select_action(np.array([0.5, 0.1, 0.0, 0.0, 0.0]))
        act_isolate = agent.select_action(np.array([6.0, 0.9, 0.5, 0.4, 0.3]))
        assert act_pass == 0
        assert act_isolate == 3

    @pytest.mark.unit
    def test_generate_paper_comparison(self):
        our_summary = {
            "accuracy": 0.9650,
            "precision": 0.9600,
            "recall": 0.9620,
            "f1": 0.9645,
            "fpr": 0.0450,
            "f1_std": 0.0319,
            "f1_ci95": [0.9326, 0.9964],
        }
        res = generate_paper_comparison(our_summary)

        assert "paper_reported_results" in res
        assert "our_independent_reproduction" in res
        assert res["paper_reported_results"]["fgi_f1"] == 0.9590
        assert res["our_independent_reproduction"]["fgi_f1_bootstrap_ci95"] == [0.9326, 0.9964]

    @pytest.mark.unit
    def test_generate_paper_comparison_raises_on_missing(self):
        incomplete_summary = {"f1": 0.96}
        with pytest.raises(ValueError, match="missing required reproduced metrics"):
            generate_paper_comparison(incomplete_summary)

