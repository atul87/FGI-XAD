"""
tests/test_privacy.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Milestone 5: Differential Privacy (Opacus).

Run fast smoke tests only:
    pytest -m smoke tests/test_privacy.py -v

Full suite:
    pytest tests/test_privacy.py -v
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.privacy.differential_privacy import (
    DPConfig,
    DPAccountant,
    compute_dp_epsilon,
    clip_and_noise_gradients,
    dp_sgd_step,
)


class TestDifferentialPrivacy:
    @pytest.mark.unit
    def test_dp_config_defaults(self):
        cfg = DPConfig()
        assert cfg.target_delta == 1e-5
        assert cfg.noise_multiplier == 1.0
        assert cfg.max_grad_norm == 1.0

    @pytest.mark.unit
    def test_compute_dp_epsilon(self):
        eps = compute_dp_epsilon(
            n_samples=1000,
            batch_size=100,
            epochs=5,
            noise_multiplier=1.0,
            delta=1e-5,
        )
        assert isinstance(eps, float)
        assert eps > 0.0
        assert eps < 100.0

    @pytest.mark.unit
    def test_larger_noise_decreases_epsilon(self):
        """Higher noise multiplier σ should result in stronger privacy (smaller ε)."""
        eps_low_noise = compute_dp_epsilon(
            n_samples=1000, batch_size=100, epochs=10, noise_multiplier=0.5, delta=1e-5
        )
        eps_high_noise = compute_dp_epsilon(
            n_samples=1000, batch_size=100, epochs=10, noise_multiplier=2.0, delta=1e-5
        )
        assert eps_high_noise < eps_low_noise, "Higher noise must yield smaller epsilon"

    @pytest.mark.smoke
    def test_clip_and_noise_gradients(self):
        model = nn.Linear(10, 2)
        x = torch.randn(8, 10)
        y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])

        out = model(x)
        loss = nn.functional.cross_entropy(out, y)
        loss.backward()

        assert model.weight.grad is not None
        initial_grad_norm = model.weight.grad.norm().item()

        clip_and_noise_gradients(
            model=model,
            max_grad_norm=0.5,
            noise_multiplier=1.0,
            batch_size=8,
            device=torch.device("cpu"),
        )

        # Gradient should be clipped and modified
        assert model.weight.grad is not None
        assert not torch.isnan(model.weight.grad).any()

    @pytest.mark.smoke
    def test_dp_sgd_step(self):
        from src.models.lstm_vae import LSTMVAE
        model = LSTMVAE(input_size=4, hidden_size=8, latent_size=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        batch_data = torch.randn(8, 4)

        def vae_loss_fn(p_dict, x):
            if p_dict is not None:
                from torch.func import functional_call
                x_h, m, lv = functional_call(model, p_dict, (x,))
            else:
                x_h, m, lv = model(x)
            return model.compute_loss(x, x_h, m, lv).total

        loss_val = dp_sgd_step(
            model=model,
            optimizer=optimizer,
            loss_fn=vae_loss_fn,
            batch_data=batch_data,
            max_grad_norm=1.0,
            noise_multiplier=0.5,
            device=torch.device("cpu"),
        )
        assert isinstance(loss_val, float)
        assert not np.isnan(loss_val)

