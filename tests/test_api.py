"""
tests/test_api.py
─────────────────────────────────────────────────────────────────────────────
Unit and integration tests for Milestone 10: FastAPI Backend Server.

Run fast smoke tests only:
    pytest -m smoke tests/test_api.py -v

Full suite:
    pytest tests/test_api.py -v
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from src.data.loaders import SyntheticLoader

from backend.main import app

client = TestClient(app)


class TestFastAPIBackend:
    @pytest.mark.smoke
    def test_health_check_endpoint(self):
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "online"
        assert data["version"] == "1.0.0"

    @pytest.mark.smoke
    def test_get_metrics_endpoint(self):
        res = client.get("/api/metrics")
        assert res.status_code == 200
        data = res.json()
        assert "summary" in data
        assert "vae_test_f1" in data["summary"]

    @pytest.mark.smoke
    def test_get_federated_status_endpoint(self):
        res = client.get("/api/federated/status")
        assert res.status_code == 200
        data = res.json()
        assert data["num_clients"] > 0
        assert len(data["clients"]) == data["num_clients"]

    @pytest.mark.smoke
    def test_post_detect_endpoint(self):
        df = SyntheticLoader(n_samples=5, seed=42).load()
        sample_dict = df.drop(columns=["Label"]).iloc[0].to_dict()

        res = client.post("/api/detect", json={"samples": [sample_dict]})
        assert res.status_code == 200
        data = res.json()
        assert data["count"] == 1
        assert "anomaly_score" in data["results"][0]
        assert "recommended_action" in data["results"][0]
