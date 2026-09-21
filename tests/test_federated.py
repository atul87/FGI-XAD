"""
tests/test_federated.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Milestone 4: Federated Learning (Flower + FedAvg).

Run fast smoke tests only:
    pytest -m smoke tests/test_federated.py -v

Full suite:
    pytest tests/test_federated.py -v
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.lstm_vae import LSTMVAE
from src.federated.client import FGIClient, get_model_parameters, set_model_parameters
from src.federated.server import FGIFedAvg
from src.federated.simulation import run_federated_simulation
from src.data.partitioning import ClientPartition


@pytest.fixture(scope="module")
def fl_dataset():
    """Synthetic dataset split for FL tests."""
    rng = np.random.default_rng(42)
    n_feat = 12
    X_train = rng.normal(0.0, 1.0, (200, n_feat)).astype(np.float32)
    y_train = np.array([0] * 160 + [1] * 40, dtype=np.int64)

    X_val = rng.normal(0.0, 1.0, (50, n_feat)).astype(np.float32)
    y_val = np.array([0] * 40 + [1] * 10, dtype=np.int64)

    X_test = rng.normal(0.0, 1.0, (50, n_feat)).astype(np.float32)
    y_test = np.array([0] * 40 + [1] * 10, dtype=np.int64)

    return X_train, y_train, X_val, y_val, X_test, y_test, n_feat


class TestModelParameters:
    @pytest.mark.unit
    def test_extract_and_inject_parameters(self, fl_dataset):
        _, _, _, _, _, _, n_feat = fl_dataset
        m1 = LSTMVAE(input_size=n_feat, hidden_size=16, latent_size=4)
        m2 = LSTMVAE(input_size=n_feat, hidden_size=16, latent_size=4)

        params = get_model_parameters(m1)
        assert isinstance(params, list)
        assert len(params) == len(list(m1.state_dict().values()))

        set_model_parameters(m2, params)

        # Confirm exact match
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            torch.testing.assert_close(p1, p2)


class TestFGIClient:
    @pytest.mark.smoke
    def test_client_fit_updates_parameters(self, fl_dataset):
        X_train, y_train, X_val, y_val, _, _, n_feat = fl_dataset
        model = LSTMVAE(input_size=n_feat, hidden_size=16, latent_size=4)

        client = FGIClient(
            client_id=0,
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            local_epochs=1,
            batch_size=32,
            lr=1e-3,
        )

        initial_params = client.get_parameters({})
        updated_params, num_samples, metrics = client.fit(initial_params, {"local_epochs": 1})

        assert len(updated_params) == len(initial_params)
        assert num_samples == len(client.X_train_normal)
        assert "train_loss" in metrics

    @pytest.mark.smoke
    def test_client_evaluate(self, fl_dataset):
        X_train, y_train, X_val, y_val, _, _, n_feat = fl_dataset
        model = LSTMVAE(input_size=n_feat, hidden_size=16, latent_size=4)

        client = FGIClient(
            client_id=0,
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
        )

        params = client.get_parameters({})
        loss, num_samples, metrics = client.evaluate(params, {})

        assert loss >= 0.0
        assert num_samples == len(X_val)
        assert "mean_score" in metrics


class TestFLSimulation:
    @pytest.mark.smoke
    def test_simulation_runs(self, fl_dataset):
        X_train, y_train, X_val, y_val, X_test, y_test, n_feat = fl_dataset
        global_model = LSTMVAE(input_size=n_feat, hidden_size=16, latent_size=4)

        # Build 2 dummy partitions
        p0 = ClientPartition(client_id=0, indices=list(range(0, 100)), strategy="iid")
        p1 = ClientPartition(client_id=1, indices=list(range(100, 200)), strategy="iid")
        partitions = [p0, p1]

        trained_model, history, test_metrics = run_federated_simulation(
            global_model=global_model,
            partitions=partitions,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            num_rounds=2,
            local_epochs=1,
            batch_size=64,
            device="cpu",
        )

        assert isinstance(trained_model, LSTMVAE)
        assert "val_loss" in history
        assert len(history["val_loss"]) == 2
        assert "f1" in test_metrics
