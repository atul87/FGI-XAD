r"""
src/privacy/differential_privacy.py
─────────────────────────────────────────────────────────────────────────────
Differential Privacy integration for FGI-XAD using Opacus.

Provides:
- DP-SGD wrapper for PyTorch models (LSTM-VAE & classifiers)
- Per-sample gradient clipping (max_grad_norm) & Gaussian noise injection (noise_multiplier)
- Privacy Accountant tracking $(\epsilon, \delta)$ budget expenditure
- Fallback privacy engine for custom manual DP-SGD if Opacus hooks require compatibility adjustments
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant

log = logging.getLogger(__name__)


@dataclass
class DPConfig:
    """Differential Privacy configuration.

    Attributes
    ----------
    target_epsilon : float | None
        Target privacy budget epsilon (ε).
    target_delta : float
        Target privacy delta (δ). Typically 1/N or 10^-5.
    noise_multiplier : float
        Gaussian noise multiplier (σ = noise_multiplier * max_grad_norm).
    max_grad_norm : float
        L2 gradient clipping bound (C).
    secure_mode : bool
        If True, use cryptographically secure random numbers for noise.
    """
    target_epsilon: float | None = None
    target_delta: float = 1e-5
    noise_multiplier: float = 1.0
    max_grad_norm: float = 1.0
    secure_mode: bool = False


class DPAccountant:
    """Tracks privacy spending (epsilon, delta) over training steps/epochs."""

    def __init__(self, target_delta: float = 1e-5) -> None:
        self.target_delta = target_delta
        self.accountant = RDPAccountant()

    def step(self, noise_multiplier: float, sample_rate: float) -> None:
        """Record a single DP-SGD step."""
        self.accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)

    def get_epsilon(self, delta: float | None = None) -> float:
        """Get current cumulative epsilon value."""
        target_d = delta if delta is not None else self.target_delta
        return float(self.accountant.get_epsilon(delta=target_d))


class DPMonitor:
    """Helper for managing Opacus PrivacyEngine attached to PyTorch models."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        data_loader: DataLoader,
        dp_config: DPConfig,
    ) -> None:
        self.dp_config = dp_config
        self.privacy_engine = PrivacyEngine(secure_mode=dp_config.secure_mode)

        self.model, self.optimizer, self.data_loader = self.privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=dp_config.noise_multiplier,
            max_grad_norm=dp_config.max_grad_norm,
        )

    def get_privacy_spent(self, delta: float | None = None) -> tuple[float, float]:
        """Compute current (epsilon, delta) privacy spent."""
        target_d = delta if delta is not None else self.dp_config.target_delta
        eps = float(self.privacy_engine.get_epsilon(target_d))
        return eps, target_d


def _legacy_aggregate_clip_noise(
    model: nn.Module,
    max_grad_norm: float,
    noise_multiplier: float,
    batch_size: int,
    device: torch.device,
) -> None:
    """DEPRECATED: Aggregate gradient clipping + noise. NOT research-grade DP-SGD.

    This function clips the *global* gradient norm (not per-example), which does
    NOT provide formal differential privacy guarantees. It remains as a legacy
    fallback. For research-valid DP, use ``dp_sgd_step()`` or ``DPMonitor``.

    .. deprecated::
        Use ``dp_sgd_step()`` for per-example clipping or ``DPMonitor`` for
        Opacus-based DP-SGD.
    """
    import warnings
    warnings.warn(
        "_legacy_aggregate_clip_noise does NOT provide DP-SGD guarantees. "
        "Use dp_sgd_step() for per-example clipping.",
        DeprecationWarning,
        stacklevel=2,
    )
    # 1. Global norm clipping (NOT per-example)
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

    # 2. Add Gaussian noise to parameter gradients
    if noise_multiplier > 0.0:
        for param in model.parameters():
            if param.grad is not None:
                noise_std = (max_grad_norm * noise_multiplier) / batch_size
                noise = torch.randn_like(param.grad, device=device) * noise_std
                param.grad.add_(noise)


# Keep the old name as an alias for backward compatibility
clip_and_noise_gradients = _legacy_aggregate_clip_noise


def dp_sgd_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    batch_data: torch.Tensor,
    max_grad_norm: float,
    noise_multiplier: float,
    device: torch.device,
) -> float:
    """Research-grade DP-SGD step with per-example gradient clipping.

    Implements the DP-SGD mechanism from Abadi et al. (2016):
    1. Compute per-example gradients
    2. Clip each example's gradient to ``max_grad_norm``
    3. Average the clipped gradients
    4. Add calibrated Gaussian noise

    Uses ``torch.func.vmap`` + ``torch.func.grad`` for per-example gradient
    computation without requiring Opacus hooks.

    Parameters
    ----------
    model : nn.Module
        The model being trained.
    optimizer : torch.optim.Optimizer
        The optimizer (will have .step() called).
    loss_fn : callable
        Function(model, single_sample) -> scalar loss.
    batch_data : torch.Tensor
        Batch of data, shape (batch_size, ...).
    max_grad_norm : float
        Per-example L2 gradient clipping bound (C).
    noise_multiplier : float
        Noise multiplier σ. Noise std = σ * C / batch_size.
    device : torch.device
        Training device.

    Returns
    -------
    float
        The mean loss value for the batch.
    """
    from torch.func import grad, vmap

    batch_size = batch_data.shape[0]
    optimizer.zero_grad()

    # Compute per-example losses
    # We use a stateless functional approach
    params = {k: v.detach().requires_grad_(True) for k, v in model.named_parameters()}

    # Fallback: compute per-example gradients via loop if vmap is unavailable
    # or model architecture is incompatible
    try:
        from torch.func import functional_call

        def compute_loss_stateless(params_dict, single_x):
            single_x = single_x.unsqueeze(0)
            return loss_fn(params_dict, single_x)

        per_example_grads = vmap(
            grad(compute_loss_stateless), in_dims=(None, 0)
        )(params, batch_data)

        # Clip per-example gradients
        clipped_grads = {}
        for name in per_example_grads:
            per_ex_g = per_example_grads[name]  # shape: (batch_size, *param_shape)
            # Compute per-example gradient norms
            flat_g = per_ex_g.reshape(batch_size, -1)
            norms = torch.norm(flat_g, dim=1, keepdim=True)  # (batch_size, 1)
            # Clip: scale down gradients that exceed max_grad_norm
            clip_factor = torch.clamp(max_grad_norm / (norms + 1e-8), max=1.0)
            clipped = per_ex_g * clip_factor.reshape(batch_size, *([1] * (per_ex_g.dim() - 1)))
            # Average over batch
            clipped_grads[name] = clipped.mean(dim=0)

        # Add noise and set gradients
        for name, param in model.named_parameters():
            if name in clipped_grads:
                noisy_grad = clipped_grads[name]
                if noise_multiplier > 0.0:
                    noise_std = (max_grad_norm * noise_multiplier) / batch_size
                    noise = torch.randn_like(noisy_grad) * noise_std
                    noisy_grad = noisy_grad + noise
                param.grad = noisy_grad.to(device)

    except (RuntimeError, TypeError) as e:
        # Fallback: per-example loop (slower but always works)
        log.debug(f"vmap DP-SGD failed ({e}), falling back to loop-based per-example clipping.")
        accumulated_grads = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
        total_loss = 0.0

        for i in range(batch_size):
            optimizer.zero_grad()
            single_x = batch_data[i:i+1]
            loss = loss_fn(None, single_x)  # None params means use model directly
            loss.backward()
            total_loss += loss.item()

            # Compute per-example gradient norm and clip
            grad_vec = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
            grad_norm = torch.norm(grad_vec)
            clip_factor = min(1.0, max_grad_norm / (grad_norm.item() + 1e-8))

            for name, param in model.named_parameters():
                if param.grad is not None:
                    accumulated_grads[name] += param.grad * clip_factor

        # Average and add noise
        for name, param in model.named_parameters():
            avg_grad = accumulated_grads[name] / batch_size
            if noise_multiplier > 0.0:
                noise_std = (max_grad_norm * noise_multiplier) / batch_size
                noise = torch.randn_like(avg_grad) * noise_std
                avg_grad = avg_grad + noise
            param.grad = avg_grad

    optimizer.step()

    # Compute loss for reporting
    with torch.no_grad():
        if hasattr(model, "compute_loss"):
            model.eval()
            x_hat, mu, log_var = model(batch_data)
            report_loss = model.compute_loss(batch_data, x_hat, mu, log_var)
            model.train()
            return report_loss.total.item() if hasattr(report_loss, "total") else float(report_loss)
        else:
            return float(loss_fn(None, batch_data).item())


def compute_dp_epsilon(
    n_samples: int,
    batch_size: int,
    epochs: int,
    noise_multiplier: float,
    delta: float = 1e-5,
) -> float:
    """Compute theoretical epsilon spending using Renyi Differential Privacy (RDP).

    Parameters
    ----------
    n_samples : int
    batch_size : int
    epochs : int
    noise_multiplier : float
    delta : float

    Returns
    -------
    float: Calculated epsilon (ε)
    """
    accountant = RDPAccountant()
    sample_rate = batch_size / n_samples
    total_steps = int(epochs * (n_samples / batch_size))

    for _ in range(total_steps):
        accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)

    return float(accountant.get_epsilon(delta=delta))
