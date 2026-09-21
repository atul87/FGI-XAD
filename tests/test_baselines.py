"""
tests/test_baselines.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Milestone 2: baseline classifiers and evaluation
metrics.

Run fast smoke tests only:
    pytest -m smoke tests/test_baselines.py -v

Full suite:
    pytest tests/test_baselines.py -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.models.classifiers import (
    LogisticRegressionBaseline,
    RandomForestBaseline,
    MLPBaseline,
    LSTMBaseline,
    build_baseline_suite,
)
from src.evaluation.metrics import (
    compute_metrics,
    compute_confusion_matrix,
    format_metrics_table,
)


# ───────────────────────────────────────────────────────────────────────────────
# Shared fixture — small binary classification dataset
# ───────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def binary_dataset():
    """Reproducible 4-way split for classification tests."""
    rng = np.random.default_rng(0)
    n_train, n_val, n_test, n_feat = 400, 100, 100, 20
    # Normal cluster centred at 0; attack cluster centred at 3
    X_normal  = rng.normal(0.0, 1.0, (n_train // 2 + n_val // 2 + n_test // 2, n_feat))
    X_attack  = rng.normal(3.0, 1.0, (n_train // 2 + n_val // 2 + n_test // 2, n_feat))
    X_all = np.vstack([X_normal, X_attack]).astype(np.float32)
    y_all = np.array([0] * len(X_normal) + [1] * len(X_attack), dtype=np.int64)
    perm  = rng.permutation(len(X_all))
    X_all, y_all = X_all[perm], y_all[perm]

    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_val,   y_val   = X_all[n_train:n_train + n_val],   y_all[n_train:n_train + n_val]
    X_test,  y_test  = X_all[n_train + n_val:], y_all[n_train + n_val:]
    return X_train, y_train, X_val, y_val, X_test, y_test


# ═══════════════════════════════════════════════════════════════════════════════
# compute_metrics
# ═══════════════════════════════════════════════════════════════════════════════

class TestComputeMetrics:
    @pytest.mark.unit
    def test_perfect_predictions(self):
        y = np.array([0, 0, 1, 1])
        metrics = compute_metrics(y, y, y_proba=np.array([0.0, 0.0, 1.0, 1.0]))
        assert metrics["accuracy"] == pytest.approx(1.0)
        assert metrics["f1"] == pytest.approx(1.0)
        assert metrics["fpr"] == pytest.approx(0.0)
        assert metrics["roc_auc"] == pytest.approx(1.0)

    @pytest.mark.unit
    def test_all_wrong_predictions(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["accuracy"] == pytest.approx(0.0)
        assert metrics["precision"] == pytest.approx(0.0)
        assert metrics["recall"] == pytest.approx(0.0)

    @pytest.mark.unit
    def test_confusion_matrix_entries(self):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 0, 0, 1])
        # TN=2, FP=1, FN=1, TP=2
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["tn"] == 2
        assert metrics["fp"] == 1
        assert metrics["fn"] == 1
        assert metrics["tp"] == 2

    @pytest.mark.unit
    def test_fpr_formula(self):
        """FPR = FP / (FP + TN)"""
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_pred = np.array([1, 1, 0, 0, 1, 1, 0, 0])  # FP=2, TN=2
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["fpr"] == pytest.approx(0.5)  # 2/(2+2)

    @pytest.mark.unit
    def test_no_proba_omits_auc(self):
        y = np.array([0, 1, 0, 1])
        metrics = compute_metrics(y, y)
        assert "roc_auc" not in metrics
        assert "pr_auc" not in metrics

    @pytest.mark.unit
    def test_all_keys_present_with_proba(self):
        y = np.array([0, 0, 1, 1])
        metrics = compute_metrics(y, y, y_proba=np.array([0.1, 0.2, 0.8, 0.9]))
        for key in ["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"]:
            assert key in metrics, f"Missing key: {key}"


# ═══════════════════════════════════════════════════════════════════════════════
# LogisticRegression
# ═══════════════════════════════════════════════════════════════════════════════

class TestLogisticRegressionBaseline:
    @pytest.mark.smoke
    def test_fit_predict_smoke(self, binary_dataset):
        X_train, y_train, _, _, X_test, y_test = binary_dataset
        model = LogisticRegressionBaseline()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert preds.shape == (len(y_test),)
        assert set(np.unique(preds)).issubset({0, 1})

    @pytest.mark.smoke
    def test_predict_proba_sums_to_one(self, binary_dataset):
        X_train, y_train, _, _, X_test, _ = binary_dataset
        model = LogisticRegressionBaseline()
        model.fit(X_train, y_train)
        probas = model.predict_proba(X_test)
        assert probas.shape == (len(X_test), 2)
        np.testing.assert_allclose(probas.sum(axis=1), 1.0, atol=1e-5)

    @pytest.mark.smoke
    def test_achieves_reasonable_f1(self, binary_dataset):
        """Well-separated clusters should give F1 > 0.7."""
        X_train, y_train, _, _, X_test, y_test = binary_dataset
        model = LogisticRegressionBaseline()
        model.fit(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)
        assert metrics["f1"] > 0.70, f"LR F1 too low: {metrics['f1']:.4f}"

    @pytest.mark.unit
    def test_train_time_recorded(self, binary_dataset):
        X_train, y_train, *_ = binary_dataset
        model = LogisticRegressionBaseline()
        assert model.train_time_seconds == 0.0
        model.fit(X_train, y_train)
        assert model.train_time_seconds > 0.0

    @pytest.mark.unit
    def test_coef_shape(self, binary_dataset):
        X_train, y_train, _, _, X_test, _ = binary_dataset
        model = LogisticRegressionBaseline()
        model.fit(X_train, y_train)
        assert model.coef.shape == (X_train.shape[1],)


# ═══════════════════════════════════════════════════════════════════════════════
# RandomForest
# ═══════════════════════════════════════════════════════════════════════════════

class TestRandomForestBaseline:
    @pytest.mark.smoke
    def test_fit_predict_smoke(self, binary_dataset):
        X_train, y_train, _, _, X_test, y_test = binary_dataset
        model = RandomForestBaseline(n_estimators=20)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert preds.shape == (len(y_test),)

    @pytest.mark.smoke
    def test_rf_beats_random(self, binary_dataset):
        """RF should easily beat 50% accuracy on well-separated data."""
        X_train, y_train, _, _, X_test, y_test = binary_dataset
        model = RandomForestBaseline(n_estimators=20)
        model.fit(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)
        assert metrics["accuracy"] > 0.7

    @pytest.mark.unit
    def test_feature_importances_shape(self, binary_dataset):
        X_train, y_train, *_ = binary_dataset
        model = RandomForestBaseline(n_estimators=10)
        model.fit(X_train, y_train)
        assert model.feature_importances.shape == (X_train.shape[1],)
        assert np.isclose(model.feature_importances.sum(), 1.0, atol=1e-5)


# ═══════════════════════════════════════════════════════════════════════════════
# MLP
# ═══════════════════════════════════════════════════════════════════════════════

class TestMLPBaseline:
    @pytest.mark.smoke
    def test_fit_predict_smoke(self, binary_dataset):
        X_train, y_train, X_val, y_val, X_test, y_test = binary_dataset
        model = MLPBaseline(hidden_sizes=[32, 16], epochs=5, batch_size=64)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        preds = model.predict(X_test)
        assert preds.shape == (len(y_test),)
        assert set(np.unique(preds)).issubset({0, 1})

    @pytest.mark.smoke
    def test_predict_proba_valid(self, binary_dataset):
        X_train, y_train, X_val, y_val, X_test, _ = binary_dataset
        model = MLPBaseline(hidden_sizes=[32], epochs=5, batch_size=64)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        probas = model.predict_proba(X_test)
        assert probas.shape == (len(X_test), 2)
        np.testing.assert_allclose(probas.sum(axis=1), 1.0, atol=1e-5)
        assert (probas >= 0).all() and (probas <= 1).all()

    @pytest.mark.smoke
    def test_early_stopping_triggers(self, binary_dataset):
        """With patience=1, training should stop well before max epochs."""
        X_train, y_train, X_val, y_val, X_test, _ = binary_dataset
        model = MLPBaseline(hidden_sizes=[16], epochs=200, patience=1, batch_size=64)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        # If early stopping fired, train time should be much less than 200 epochs
        assert model.train_time_seconds < 30.0  # generous wall-time bound

    @pytest.mark.unit
    def test_mlp_learns_something(self, binary_dataset):
        """After enough epochs, MLP accuracy should exceed 60%."""
        X_train, y_train, X_val, y_val, X_test, y_test = binary_dataset
        model = MLPBaseline(hidden_sizes=[64, 32], epochs=30, patience=15, batch_size=64)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        metrics = model.evaluate(X_test, y_test)
        assert metrics["accuracy"] > 0.60, f"MLP accuracy unexpectedly low: {metrics['accuracy']:.4f}"


# ═══════════════════════════════════════════════════════════════════════════════
# LSTM
# ═══════════════════════════════════════════════════════════════════════════════

class TestLSTMBaseline:
    @pytest.mark.smoke
    def test_fit_predict_smoke(self, binary_dataset):
        X_train, y_train, X_val, y_val, X_test, y_test = binary_dataset
        model = LSTMBaseline(hidden_size=32, epochs=5, batch_size=64, sequence_length=1)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        preds = model.predict(X_test)
        assert preds.shape == (len(y_test),)

    @pytest.mark.smoke
    def test_predict_proba_valid(self, binary_dataset):
        X_train, y_train, X_val, y_val, X_test, _ = binary_dataset
        model = LSTMBaseline(hidden_size=16, epochs=5, batch_size=64)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        probas = model.predict_proba(X_test)
        assert probas.shape == (len(X_test), 2)
        np.testing.assert_allclose(probas.sum(axis=1), 1.0, atol=1e-5)

    @pytest.mark.unit
    def test_lstm_sequence_length_2(self, binary_dataset):
        """sequence_length=2 should work if input_size is divisible by 2."""
        X_train, y_train, X_val, y_val, X_test, _ = binary_dataset
        # input_size=20, seq_len=2 → feature_size=10
        model = LSTMBaseline(hidden_size=16, epochs=3, batch_size=64, sequence_length=2)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        preds = model.predict(X_test)
        assert preds.shape == (len(X_test),)


# ═══════════════════════════════════════════════════════════════════════════════
# build_baseline_suite
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildBaselineSuite:
    @pytest.mark.unit
    def test_returns_four_models(self):
        models = build_baseline_suite()
        assert len(models) == 4

    @pytest.mark.unit
    def test_model_names_unique(self):
        models = build_baseline_suite()
        names = [m.name for m in models]
        assert len(names) == len(set(names))

    @pytest.mark.unit
    def test_feature_names_propagated(self):
        feat = ["f1", "f2", "f3"]
        models = build_baseline_suite(feature_names=feat)
        for m in models:
            assert m.feature_names == feat

    @pytest.mark.smoke
    def test_all_models_fit_and_predict(self, binary_dataset):
        X_train, y_train, X_val, y_val, X_test, y_test = binary_dataset
        models = build_baseline_suite()
        for m in models:
            if hasattr(m, "_net"):
                m.fit(X_train, y_train, X_val=X_val, y_val=y_val)  # type: ignore[call-arg]
            else:
                m.fit(X_train, y_train)
            preds = m.predict(X_test)
            assert preds.shape == (len(y_test),), f"{m.name}: wrong prediction shape"
            assert set(np.unique(preds)).issubset({0, 1}), f"{m.name}: non-binary predictions"


# ═══════════════════════════════════════════════════════════════════════════════
# Confusion matrix helper
# ═══════════════════════════════════════════════════════════════════════════════

class TestComputeConfusionMatrix:
    @pytest.mark.unit
    def test_returns_correct_shape(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 0])
        cm = compute_confusion_matrix(y_true, y_pred)
        assert cm.shape == (2, 2)

    @pytest.mark.unit
    def test_saves_file(self, tmp_path):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        save_path = tmp_path / "cm.png"
        compute_confusion_matrix(y_true, y_pred, save_path=save_path)
        assert save_path.exists()
        assert save_path.stat().st_size > 0


# ═══════════════════════════════════════════════════════════════════════════════
# format_metrics_table
# ═══════════════════════════════════════════════════════════════════════════════

class TestFormatMetricsTable:
    @pytest.mark.unit
    def test_contains_model_names(self):
        results = {
            "LR": {"accuracy": 0.91, "f1": 0.89, "fpr": 0.12},
            "RF": {"accuracy": 0.95, "f1": 0.94, "fpr": 0.06},
        }
        table = format_metrics_table(results)
        assert "LR" in table
        assert "RF" in table

    @pytest.mark.unit
    def test_table_is_string(self):
        results = {"Model": {"accuracy": 0.5}}
        table = format_metrics_table(results)
        assert isinstance(table, str)
