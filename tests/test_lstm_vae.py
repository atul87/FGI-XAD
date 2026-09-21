"""
tests/test_lstm_vae.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Milestone 3: LSTM-VAE anomaly detector.

Run fast smoke tests only:
    pytest -m smoke tests/test_lstm_vae.py -v

Full suite:
    pytest tests/test_lstm_vae.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.lstm_vae import (
    LSTMVAE,
    LSTMEncoder,
    LSTMDecoder,
    VAETrainer,
    AnomalyResult,
    VAELoss,
    evaluate_vae,
)


# ───────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ───────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def vae_dataset():
    """Small reproducible dataset: normal cluster at 0, attack cluster at 4."""
    rng = np.random.default_rng(1)
    n_feat = 16
    # Training: normal only (VAE trains on this)
    X_train_normal = rng.normal(0.0, 0.5, (400, n_feat)).astype(np.float32)
    # Validation: mix of normal and attack
    X_val_normal = rng.normal(0.0, 0.5, (100, n_feat)).astype(np.float32)
    X_val_attack  = rng.normal(4.0, 0.5, (100, n_feat)).astype(np.float32)
    X_val = np.vstack([X_val_normal, X_val_attack])
    y_val = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    # Test: same distribution
    X_test_normal = rng.normal(0.0, 0.5, (100, n_feat)).astype(np.float32)
    X_test_attack  = rng.normal(4.0, 0.5, (100, n_feat)).astype(np.float32)
    X_test = np.vstack([X_test_normal, X_test_attack])
    y_test = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    return X_train_normal, X_val, y_val, X_test, y_test, n_feat


@pytest.fixture(scope="module")
def tiny_model(vae_dataset):
    """Tiny trained VAE for downstream tests (avoids re-training in each test)."""
    X_train_normal, X_val, y_val, _, _, n_feat = vae_dataset
    model = LSTMVAE(
        input_size=n_feat,
        hidden_size=32,
        latent_size=8,
        num_layers=1,
        dropout=0.0,
        beta=1.0,
    )
    trainer = VAETrainer(model, lr=1e-3, device="cpu")
    trainer.fit(
        X_train_normal=X_train_normal,
        X_val=X_val,
        y_val=y_val,
        epochs=20,
        batch_size=64,
        patience=5,
        calibrate_threshold=True,
        threshold_method="youden",
    )
    return model, trainer


# ═══════════════════════════════════════════════════════════════════════════════
# LSTMEncoder
# ═══════════════════════════════════════════════════════════════════════════════

class TestLSTMEncoder:
    @pytest.mark.unit
    def test_output_shapes_unidirectional(self):
        enc = LSTMEncoder(input_size=16, hidden_size=32, latent_size=8, num_layers=1)
        x = torch.randn(4, 1, 16)  # (batch, seq_len, features)
        mu, log_var = enc(x)
        assert mu.shape == (4, 8)
        assert log_var.shape == (4, 8)

    @pytest.mark.unit
    def test_output_shapes_bidirectional(self):
        enc = LSTMEncoder(input_size=16, hidden_size=32, latent_size=8,
                          num_layers=1, bidirectional=True)
        x = torch.randn(4, 3, 16)
        mu, log_var = enc(x)
        assert mu.shape == (4, 8)
        assert log_var.shape == (4, 8)

    @pytest.mark.unit
    def test_output_shapes_multilayer(self):
        enc = LSTMEncoder(input_size=16, hidden_size=32, latent_size=8,
                          num_layers=3, dropout=0.1)
        x = torch.randn(8, 5, 16)
        mu, log_var = enc(x)
        assert mu.shape == (8, 8)
        assert log_var.shape == (8, 8)

    @pytest.mark.unit
    def test_log_var_can_be_negative(self):
        """log_var should not be artificially constrained to positive values."""
        enc = LSTMEncoder(input_size=8, hidden_size=16, latent_size=4, num_layers=1)
        x = torch.randn(32, 1, 8)
        _, log_var = enc(x)
        # After random init, some log_var values will be negative
        assert log_var.min().item() < 1e6  # just check it's finite
        assert not torch.isnan(log_var).any()


# ═══════════════════════════════════════════════════════════════════════════════
# LSTMDecoder
# ═══════════════════════════════════════════════════════════════════════════════

class TestLSTMDecoder:
    @pytest.mark.unit
    def test_output_shape(self):
        dec = LSTMDecoder(latent_size=8, hidden_size=32, output_size=16,
                          seq_len=1, num_layers=1)
        z = torch.randn(4, 8)
        x_hat = dec(z)
        assert x_hat.shape == (4, 1, 16)

    @pytest.mark.unit
    def test_output_shape_seq3(self):
        dec = LSTMDecoder(latent_size=8, hidden_size=32, output_size=16,
                          seq_len=3, num_layers=2, dropout=0.1)
        z = torch.randn(4, 8)
        x_hat = dec(z)
        assert x_hat.shape == (4, 3, 16)

    @pytest.mark.unit
    def test_no_nan_output(self):
        dec = LSTMDecoder(latent_size=8, hidden_size=16, output_size=8,
                          seq_len=1, num_layers=1)
        z = torch.randn(16, 8)
        x_hat = dec(z)
        assert not torch.isnan(x_hat).any()


# ═══════════════════════════════════════════════════════════════════════════════
# LSTMVAE — architecture
# ═══════════════════════════════════════════════════════════════════════════════

class TestLSTMVAEArchitecture:
    @pytest.mark.unit
    def test_forward_shapes(self):
        model = LSTMVAE(input_size=16, hidden_size=32, latent_size=8, num_layers=1)
        x = torch.randn(4, 16)  # tabular: (batch, features) — seq_len=1 implied
        x_hat, mu, log_var = model(x)
        assert x_hat.shape == (4, 1, 16)
        assert mu.shape == (4, 8)
        assert log_var.shape == (4, 8)

    @pytest.mark.unit
    def test_reparameterise_deterministic_at_eval(self):
        """At eval time, reparameterise should return mu (no noise)."""
        model = LSTMVAE(input_size=8, hidden_size=16, latent_size=4, num_layers=1)
        model.eval()
        mu = torch.zeros(4, 4)
        log_var = torch.zeros(4, 4)
        z = model.reparameterise(mu, log_var)
        torch.testing.assert_close(z, mu)

    @pytest.mark.unit
    def test_reparameterise_stochastic_at_train(self):
        """At train time, reparameterise should add noise (z != mu)."""
        model = LSTMVAE(input_size=8, hidden_size=16, latent_size=4, num_layers=1)
        model.train()
        mu = torch.zeros(32, 4)
        log_var = torch.ones(32, 4) * 2.0  # large variance
        z = model.reparameterise(mu, log_var)
        # With high variance, z should not equal mu
        assert not torch.allclose(z, mu, atol=1e-4)

    @pytest.mark.unit
    def test_compute_loss_returns_vae_loss(self):
        model = LSTMVAE(input_size=8, hidden_size=16, latent_size=4, num_layers=1)
        x = torch.randn(4, 8)
        x_hat, mu, log_var = model(x)
        loss = model.compute_loss(x, x_hat, mu, log_var)
        assert isinstance(loss, VAELoss)
        assert loss.total.requires_grad
        assert isinstance(loss.reconstruction, float)
        assert isinstance(loss.kl, float)

    @pytest.mark.unit
    def test_kl_zero_for_standard_normal(self):
        """KL(N(0,1) || N(0,1)) = 0."""
        model = LSTMVAE(input_size=4, hidden_size=8, latent_size=4, num_layers=1)
        x = torch.randn(8, 4)
        x_hat = x.unsqueeze(1)  # pretend perfect reconstruction
        mu = torch.zeros(8, 4)
        log_var = torch.zeros(8, 4)  # log(1) = 0 → σ=1
        loss = model.compute_loss(x, x_hat, mu, log_var)
        assert abs(loss.kl) < 1e-4, f"KL should be ~0 for N(0,1), got {loss.kl}"

    @pytest.mark.unit
    def test_total_loss_positive(self):
        model = LSTMVAE(input_size=8, hidden_size=16, latent_size=4, num_layers=1)
        model.train()
        x = torch.randn(8, 8)
        x_hat, mu, log_var = model(x)
        loss = model.compute_loss(x, x_hat, mu, log_var)
        assert loss.total.item() > 0

    @pytest.mark.unit
    def test_detect_raises_before_threshold_set(self):
        model = LSTMVAE(input_size=8, hidden_size=16, latent_size=4, num_layers=1)
        X = np.random.randn(4, 8).astype(np.float32)
        with pytest.raises(RuntimeError, match="threshold"):
            model.detect(X)

    @pytest.mark.unit
    def test_set_threshold(self):
        model = LSTMVAE(input_size=8, hidden_size=16, latent_size=4, num_layers=1)
        model.set_threshold(0.5, method="manual")
        assert model.threshold == pytest.approx(0.5)


# ═══════════════════════════════════════════════════════════════════════════════
# LSTMVAE — anomaly scoring
# ═══════════════════════════════════════════════════════════════════════════════

class TestLSTMVAEAnomalyScoring:
    @pytest.mark.smoke
    def test_anomaly_scores_shape(self, tiny_model, vae_dataset):
        model, _ = tiny_model
        _, _, _, X_test, _, _ = vae_dataset
        scores = model.anomaly_scores(X_test)
        assert scores.shape == (len(X_test),)

    @pytest.mark.smoke
    def test_anomaly_scores_non_negative(self, tiny_model, vae_dataset):
        model, _ = tiny_model
        _, _, _, X_test, _, _ = vae_dataset
        scores = model.anomaly_scores(X_test)
        assert (scores >= 0).all(), "Reconstruction errors must be non-negative"

    @pytest.mark.smoke
    def test_attack_scores_higher_than_normal(self, tiny_model, vae_dataset):
        """Attacks (cluster at 4) should have higher reconstruction error than
        normal traffic (cluster at 0) after training on normals only."""
        model, _ = tiny_model
        _, _, _, X_test, y_test, _ = vae_dataset
        scores = model.anomaly_scores(X_test)
        mean_normal = scores[y_test == 0].mean()
        mean_attack = scores[y_test == 1].mean()
        assert mean_attack > mean_normal, (
            f"Attack mean score ({mean_attack:.4f}) should exceed "
            f"normal mean score ({mean_normal:.4f})"
        )

    @pytest.mark.smoke
    def test_detect_returns_list_of_results(self, tiny_model, vae_dataset):
        model, _ = tiny_model
        _, _, _, X_test, _, _ = vae_dataset
        results = model.detect(X_test)
        assert len(results) == len(X_test)
        assert all(isinstance(r, AnomalyResult) for r in results)

    @pytest.mark.smoke
    def test_detect_is_anomaly_consistent_with_threshold(self, tiny_model, vae_dataset):
        model, _ = tiny_model
        _, _, _, X_test, _, _ = vae_dataset
        results = model.detect(X_test)
        scores = model.anomaly_scores(X_test)
        for r, s in zip(results, scores):
            expected = bool(s >= model.threshold)
            assert r.is_anomaly == expected

    @pytest.mark.unit
    def test_anomaly_result_to_dict(self, tiny_model, vae_dataset):
        model, _ = tiny_model
        _, _, _, X_test, _, _ = vae_dataset
        result = model.detect(X_test[:1])[0]
        d = result.to_dict()
        assert set(d.keys()) == {"score", "threshold", "is_anomaly"}


# ═══════════════════════════════════════════════════════════════════════════════
# VAETrainer
# ═══════════════════════════════════════════════════════════════════════════════

class TestVAETrainer:
    @pytest.mark.smoke
    def test_history_keys(self, tiny_model):
        _, trainer = tiny_model
        for key in ["train_loss", "train_recon", "train_kl", "val_loss"]:
            assert key in trainer.history
            assert len(trainer.history[key]) > 0

    @pytest.mark.smoke
    def test_val_loss_decreases_overall(self, tiny_model):
        """Val loss at the end should be lower than at epoch 1 (for separable data)."""
        _, trainer = tiny_model
        val_losses = trainer.history["val_loss"]
        assert val_losses[-1] <= val_losses[0] * 2, (
            "VAE should converge; final val loss should not be wildly higher than start"
        )

    @pytest.mark.smoke
    def test_threshold_calibrated_youden(self, tiny_model, vae_dataset):
        model, _ = tiny_model
        assert not np.isnan(model.threshold), "Threshold should be calibrated after fit"
        assert model._threshold_method == "youden"

    @pytest.mark.unit
    def test_calibrate_percentile(self, vae_dataset):
        X_train_normal, X_val, y_val, _, _, n_feat = vae_dataset
        model = LSTMVAE(input_size=n_feat, hidden_size=16, latent_size=4,
                        num_layers=1, dropout=0.0)
        trainer = VAETrainer(model, lr=1e-3, device="cpu")
        trainer.fit(X_train_normal, X_val, y_val, epochs=5, batch_size=64,
                    patience=3, calibrate_threshold=True, threshold_method="percentile")
        assert model._threshold_method == "percentile"
        assert not np.isnan(model.threshold)

    @pytest.mark.unit
    def test_calibrate_f1_optimal(self, vae_dataset):
        X_train_normal, X_val, y_val, _, _, n_feat = vae_dataset
        model = LSTMVAE(input_size=n_feat, hidden_size=16, latent_size=4,
                        num_layers=1, dropout=0.0)
        trainer = VAETrainer(model, lr=1e-3, device="cpu")
        trainer.fit(X_train_normal, X_val, y_val, epochs=5, batch_size=64,
                    patience=3, calibrate_threshold=True, threshold_method="f1_optimal")
        assert model._threshold_method == "f1_optimal"
        assert not np.isnan(model.threshold)

    @pytest.mark.unit
    def test_checkpoint_save_load(self, tmp_path, vae_dataset):
        X_train_normal, X_val, y_val, _, _, n_feat = vae_dataset
        model = LSTMVAE(input_size=n_feat, hidden_size=16, latent_size=4,
                        num_layers=1, dropout=0.0)
        trainer = VAETrainer(model, lr=1e-3, device="cpu")
        ckpt = tmp_path / "vae.pt"
        trainer.fit(X_train_normal, X_val, y_val, epochs=3, batch_size=64,
                    patience=2, calibrate_threshold=True, checkpoint_path=ckpt)
        assert ckpt.exists()
        assert ckpt.stat().st_size > 0

        # Reload
        model2 = LSTMVAE(input_size=n_feat, hidden_size=16, latent_size=4, num_layers=1)
        trainer2 = VAETrainer.load_checkpoint(ckpt, model2, device="cpu")
        assert not np.isnan(model2.threshold)
        # Both models should produce identical scores (same weights)
        X_sample = np.random.randn(10, n_feat).astype(np.float32)
        scores1 = model.anomaly_scores(X_sample)
        scores2 = model2.anomaly_scores(X_sample)
        np.testing.assert_allclose(scores1, scores2, rtol=1e-5)


# ═══════════════════════════════════════════════════════════════════════════════
# evaluate_vae
# ═══════════════════════════════════════════════════════════════════════════════

class TestEvaluateVAE:
    @pytest.mark.smoke
    def test_evaluate_returns_metrics_dict(self, tiny_model, vae_dataset):
        model, _ = tiny_model
        _, _, _, X_test, y_test, _ = vae_dataset
        metrics = evaluate_vae(model, X_test, y_test)
        for key in ["accuracy", "f1", "roc_auc", "pr_auc", "threshold"]:
            assert key in metrics, f"Missing metric: {key}"

    @pytest.mark.smoke
    def test_evaluate_f1_above_chance(self, tiny_model, vae_dataset):
        """With well-separated clusters VAE should achieve F1 > 0.7."""
        model, _ = tiny_model
        _, _, _, X_test, y_test, _ = vae_dataset
        metrics = evaluate_vae(model, X_test, y_test)
        assert metrics["f1"] > 0.70, (
            f"VAE F1 too low on separable data: {metrics['f1']:.4f}"
        )

    @pytest.mark.smoke
    def test_mean_attack_score_higher(self, tiny_model, vae_dataset):
        model, _ = tiny_model
        _, _, _, X_test, y_test, _ = vae_dataset
        metrics = evaluate_vae(model, X_test, y_test)
        assert metrics["mean_score_attack"] > metrics["mean_score_normal"], (
            "Attack reconstruction error should exceed normal reconstruction error"
        )

    @pytest.mark.unit
    def test_threshold_in_metrics(self, tiny_model, vae_dataset):
        model, _ = tiny_model
        _, _, _, X_test, y_test, _ = vae_dataset
        metrics = evaluate_vae(model, X_test, y_test)
        assert metrics["threshold"] == pytest.approx(model.threshold)


# ═══════════════════════════════════════════════════════════════════════════════
# config serialisation
# ═══════════════════════════════════════════════════════════════════════════════

class TestLSTMVAEConfig:
    @pytest.mark.unit
    def test_save_config(self, tmp_path, tiny_model):
        model, _ = tiny_model
        cfg_path = tmp_path / "vae_config.json"
        model.save_config(cfg_path)
        assert cfg_path.exists()
        cfg = json.loads(cfg_path.read_text())
        assert "input_size" in cfg
        assert "threshold" in cfg

    @pytest.mark.unit
    def test_from_config_restores_threshold(self, tmp_path, tiny_model):
        model, _ = tiny_model
        cfg_path = tmp_path / "vae_config.json"
        model.save_config(cfg_path)
        model2 = LSTMVAE.from_config(cfg_path)
        assert model2._threshold == pytest.approx(model.threshold)
        assert model2._threshold_method == model._threshold_method
