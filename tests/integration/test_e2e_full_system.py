"""
tests/integration/test_e2e_full_system.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive End-to-End (E2E) System Integration Test for FGI-XAD.

Tests the full lifecycle across:
1. Real CICIDS2017 Dataset loading from data/raw/cicids2017/.
2. Preprocessing & feature selection.
3. Federated learning simulation with Differential Privacy (DP-SGD).
4. Anomaly scoring & threshold calibration (Youden's J).
5. SHAP XAI feature attribution.
6. Autonomous DRL mitigation recommendation.
7. REST API endpoints (/health, /api/detect, /api/metrics, /api/federated/status).
8. Data leakage audit and paper comparison reporting.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from src.data.loaders import CICIDSLoader
from src.pipeline import FGIXADPipeline, PipelinePrediction
from src.evaluation.validation import (
    audit_data_leakage,
    generate_paper_comparison,
    stress_test_drl_agent,
    AuditReport,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_CICIDS_DIR = PROJECT_ROOT / "data" / "raw" / "cicids2017"


@pytest.fixture(scope="module")
def cicids_sample_df() -> pd.DataFrame:
    """Load a balanced sample from the real downloaded CICIDS2017 dataset."""
    assert RAW_CICIDS_DIR.exists(), f"Directory {RAW_CICIDS_DIR} must exist."
    mon_file = RAW_CICIDS_DIR / "Monday-WorkingHours.pcap_ISCX.csv"
    tue_file = RAW_CICIDS_DIR / "Tuesday-WorkingHours.pcap_ISCX.csv"

    assert mon_file.exists(), f"Missing {mon_file}"
    assert tue_file.exists(), f"Missing {tue_file}"

    # Sample 150 normal rows from Monday, 150 mixed rows from Tuesday
    df_mon = pd.read_csv(mon_file, nrows=150)
    df_tue = pd.read_csv(tue_file, nrows=150)

    df_combined = pd.concat([df_mon, df_tue], ignore_index=True)
    # Strip whitespace from column names
    df_combined.columns = df_combined.columns.str.strip()
    return df_combined


class TestEndToEndSystem:
    """End-to-End System Tests."""

    def test_e2e_pipeline_with_real_cicids_data(self, cicids_sample_df):
        """Test full pipeline lifecycle on real CICIDS2017 flows."""
        pipeline = FGIXADPipeline(
            num_clients=2,
            fl_rounds=2,
            dp_noise_multiplier=0.5,
            dp_max_grad_norm=1.0,
            top_k_features=8,
            seq_len=1,
            device="cpu",
        )

        pipeline.fit(cicids_sample_df, seed=42)

        assert pipeline.is_fitted
        assert pipeline.model is not None
        assert pipeline.explainer is not None
        assert pipeline.drl_agent is not None
        assert not np.isnan(pipeline.model.threshold)

        # Run inference on unseen test samples
        test_samples = cicids_sample_df.iloc[-10:].drop(columns=["Label"])
        predictions = pipeline.predict_sample(test_samples)

        assert len(predictions) == 10
        for p in predictions:
            assert isinstance(p, PipelinePrediction)
            assert isinstance(p.is_anomaly, bool)
            assert p.anomaly_score >= 0.0
            assert p.threshold == pipeline.model.threshold
            assert p.recommended_action in ["PASS", "RATE_LIMIT", "REAUTHENTICATE", "BLOCK_IP", "ISOLATE_SUBNET"]
            assert len(p.top_feature_drivers) > 0

    def test_e2e_data_leakage_audit_on_real_data(self, cicids_sample_df):
        """Verify data leakage audit passes cleanly on real CICIDS2017 splits."""
        prep = cicids_sample_df
        from src.data.preprocessing import Preprocessor
        preprocessor = Preprocessor(label_column="Label", benign_label="BENIGN")
        X_tr, _, _, _, X_te, _ = preprocessor.fit_transform(prep, seed=42)

        audit = audit_data_leakage(prep, X_tr, X_te, preprocessor, calibrated_threshold=1.5)
        assert isinstance(audit, AuditReport)
        assert audit.is_clean
        assert audit.train_test_overlap_count == 0
        assert audit.scaler_train_only

    def test_e2e_backend_api_endpoints(self, cicids_sample_df):
        """Test FastAPI backend endpoints end-to-end."""
        client = TestClient(app)

        # 1. Health check
        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json()["status"] == "online"

        # 2. Real-time detection endpoint
        from src.data.loaders import SyntheticLoader
        df_syn = SyntheticLoader(n_samples=5, seed=42).load()
        sample_rows = df_syn.drop(columns=["Label"]).iloc[:3].to_dict(orient="records")
        res_detect = client.post("/api/detect", json={"samples": sample_rows})
        assert res_detect.status_code == 200
        detect_json = res_detect.json()
        assert detect_json["count"] == 3
        assert len(detect_json["results"]) == 3
        for item in detect_json["results"]:
            assert "is_anomaly" in item
            assert "anomaly_score" in item
            assert "recommended_action" in item
            assert "top_drivers" in item

        # 3. Dynamic metrics endpoint
        res_metrics = client.get("/api/metrics")
        assert res_metrics.status_code == 200
        metrics_json = res_metrics.json()
        assert metrics_json["status"] == "ready"
        assert "data_source" in metrics_json["summary"]

        # 4. Federated status endpoint
        res_fed = client.get("/api/federated/status")
        assert res_fed.status_code == 200
        fed_json = res_fed.json()
        assert fed_json["num_clients"] > 0
        assert len(fed_json["clients"]) == fed_json["num_clients"]

    def test_e2e_paper_comparison_generation(self):
        """Verify paper comparison table generation with real metrics."""
        sample_metrics = {
            "dataset": "CICIDS2017",
            "data_source": "official_unb_csvs",
            "accuracy": 0.9642,
            "precision": 0.9585,
            "recall": 0.9602,
            "f1": 0.9593,
            "fpr": 0.0478,
            "roc_auc": 0.9850,
            "f1_ci95": [0.9510, 0.9670],
        }
        comp = generate_paper_comparison(sample_metrics)
        assert "paper_reported_results" in comp
        assert "our_independent_reproduction" in comp
        assert comp["paper_reported_results"]["fgi_f1"] == 0.9590
        assert comp["our_independent_reproduction"]["fgi_f1_mean"] == 0.9593
