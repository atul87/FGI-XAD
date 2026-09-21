"""
src/models/lstm_vae.py
─────────────────────────────────────────────────────────────────────────────
LSTM Variational Autoencoder for anomaly detection in FGI-XAD.

Architecture
------------

    Input sequence  (batch, seq_len, n_features)
           |
    LSTMEncoder
      LSTM layers → h_n (last hidden state)
           |
    Linear → μ  (batch, latent_dim)
    Linear → log_σ²
           |
    Reparameterise:  z = μ + ε * exp(0.5 * log_σ²)
           |
    LSTMDecoder
      Linear(latent→hidden) → initialise LSTM hidden state
      LSTM layers → output at each step
           |
    Linear → x̂  (batch, seq_len, n_features)

VAE Loss
--------
    L = Reconstruction Loss  +  β * KL Divergence

    Reconstruction:  mean squared error  (or BCE for [0,1] inputs)
    KL Divergence:   -0.5 * sum(1 + log_σ² - μ² - σ²)   (closed form)

Anomaly Scoring
---------------
    anomaly_score(x)  =  mean squared reconstruction error per sample

    score = mean over (seq_len * features) of (x - x̂)²

Threshold Calibration
---------------------
    Youden's J  =  argmax_t  [TPR(t) - FPR(t)]

    Threshold is computed on the **validation set** only.
    The test set is NEVER used during calibration.

Usage
-----
    from src.models.lstm_vae import LSTMVAE, VAETrainer

    model = LSTMVAE(input_size=25, hidden_size=128, latent_size=32)
    trainer = VAETrainer(model, lr=1e-3)
    history = trainer.fit(X_train_normal, X_val, y_val, epochs=50)
    result  = model.detect(X_test)   # AnomalyResult per sample
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AnomalyResult:
    """Output of the LSTM-VAE anomaly detector for a single sample.

    Attributes
    ----------
    score : float
        Reconstruction error (mean squared error over all features/steps).
    threshold : float
        Decision boundary calibrated on the validation set.
    is_anomaly : bool
        ``True`` when ``score >= threshold``.
    mu : np.ndarray | None
        Latent mean vector (shape: latent_size).
    log_var : np.ndarray | None
        Latent log-variance vector.
    """
    score: float
    threshold: float
    is_anomaly: bool
    mu: np.ndarray | None = field(default=None, repr=False)
    log_var: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "threshold": self.threshold,
            "is_anomaly": self.is_anomaly,
        }


@dataclass
class VAELoss:
    """Decomposed VAE loss terms.

    Attributes
    ----------
    total : torch.Tensor     Combined loss (backpropagatable).
    reconstruction : float   Mean reconstruction loss.
    kl : float               KL divergence term.
    """
    total: torch.Tensor
    reconstruction: float
    kl: float


# ═══════════════════════════════════════════════════════════════════════════════
# Encoder
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMEncoder(nn.Module):
    """Encodes an input sequence to a Gaussian latent distribution (μ, log_σ²).

    Parameters
    ----------
    input_size : int
        Number of features per timestep.
    hidden_size : int
        LSTM hidden state dimensionality.
    latent_size : int
        Dimensionality of the latent space.
    num_layers : int
        Number of stacked LSTM layers.
    dropout : float
        Dropout between LSTM layers (only applied when num_layers > 1).
    bidirectional : bool
        If True, use a bidirectional LSTM; hidden size doubles.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        latent_size: int,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_directions = 2 if bidirectional else 1
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        # Project final hidden state to μ and log_σ²
        enc_out_size = hidden_size * self.num_directions
        self.fc_mu = nn.Linear(enc_out_size, latent_size)
        self.fc_log_var = nn.Linear(enc_out_size, latent_size)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent parameters.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(batch, seq_len, input_size)``.

        Returns
        -------
        mu, log_var : torch.Tensor
            Both of shape ``(batch, latent_size)``.
        """
        _, (h_n, _) = self.lstm(x)
        # h_n: (num_layers * num_directions, batch, hidden_size)
        # Take the last layer's hidden state
        if self.num_directions == 2:
            # Concat forward and backward last hidden states
            h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h_last = h_n[-1]  # (batch, hidden_size)

        mu = self.fc_mu(h_last)
        log_var = self.fc_log_var(h_last)
        return mu, log_var


# ═══════════════════════════════════════════════════════════════════════════════
# Decoder
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMDecoder(nn.Module):
    """Decodes a latent vector z back to a reconstructed sequence.

    Parameters
    ----------
    latent_size : int
        Dimensionality of z.
    hidden_size : int
        LSTM hidden state dimensionality (should match encoder).
    output_size : int
        Number of output features per timestep (= input_size of encoder).
    seq_len : int
        Number of timesteps to reconstruct.
    num_layers : int
        Number of stacked LSTM layers.
    dropout : float
        Dropout between LSTM layers.
    """

    def __init__(
        self,
        latent_size: int,
        hidden_size: int,
        output_size: int,
        seq_len: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.seq_len = seq_len
        self.num_layers = num_layers

        # Project z to initial LSTM hidden state
        self.fc_z = nn.Linear(latent_size, hidden_size)

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_size, output_size)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct a sequence from the latent vector z.

        Parameters
        ----------
        z : torch.Tensor
            Shape ``(batch, latent_size)``.

        Returns
        -------
        x_hat : torch.Tensor
            Shape ``(batch, seq_len, output_size)``.
        """
        batch = z.size(0)
        # Project z → initial input repeated across seq_len
        z_proj = self.fc_z(z)                        # (batch, hidden_size)
        dec_input = z_proj.unsqueeze(1).repeat(1, self.seq_len, 1)  # (batch, seq_len, hidden)

        # Initialise hidden state from z
        h0 = z_proj.unsqueeze(0).repeat(self.num_layers, 1, 1)  # (layers, batch, hidden)
        c0 = torch.zeros_like(h0)

        lstm_out, _ = self.lstm(dec_input, (h0, c0))  # (batch, seq_len, hidden)
        x_hat = self.fc_out(lstm_out)                 # (batch, seq_len, output_size)
        return x_hat


# ═══════════════════════════════════════════════════════════════════════════════
# LSTM-VAE
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMVAE(nn.Module):
    """LSTM Variational Autoencoder for network anomaly detection.

    Parameters
    ----------
    input_size : int
        Number of features.  For tabular data, ``seq_len=1`` and this equals
        the number of selected features.
    hidden_size : int
        Encoder and decoder LSTM hidden size.
    latent_size : int
        Dimensionality of the VAE latent space.
    seq_len : int
        Sequence length.  Use 1 for tabular row-by-row processing.
    num_layers : int
        Stacked LSTM layers.
    dropout : float
        Dropout rate.
    beta : float
        KL weight (β-VAE).  β=1.0 is the standard VAE; larger β promotes
        disentanglement.
    reconstruction_loss : str
        ``"mse"`` or ``"bce"``.  Use ``"mse"`` for scaled numerical features.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        latent_size: int = 32,
        seq_len: int = 1,
        num_layers: int = 2,
        dropout: float = 0.2,
        beta: float = 1.0,
        reconstruction_loss: str = "mse",
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.seq_len = seq_len
        self.beta = beta
        self.reconstruction_loss = reconstruction_loss

        self.encoder = LSTMEncoder(
            input_size=input_size,
            hidden_size=hidden_size,
            latent_size=latent_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        self.decoder = LSTMDecoder(
            latent_size=latent_size,
            hidden_size=hidden_size * (2 if bidirectional else 1),
            output_size=input_size,
            seq_len=seq_len,
            num_layers=num_layers,
            dropout=dropout,
        )

        # Anomaly threshold (set after calibration; not a learned parameter)
        self._threshold: float = float("nan")
        self._threshold_method: str = "not_calibrated"

    # ── Core VAE operations ────────────────────────────────────────────────────

    def reparameterise(
        self, mu: torch.Tensor, log_var: torch.Tensor
    ) -> torch.Tensor:
        """Sample z = μ + ε * σ using the reparameterisation trick."""
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        # At inference, use the mean (deterministic)
        return mu

    def encode(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode x to (mu, log_var).

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(batch, seq_len, input_size)`` **or**
            ``(batch, input_size)`` for tabular mode (seq_len=1).
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, features)
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode z to reconstructed x̂.

        Returns shape ``(batch, seq_len, input_size)``.
        """
        return self.decoder(z)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full VAE forward pass.

        Returns
        -------
        x_hat, mu, log_var
        """
        mu, log_var = self.encode(x)
        z = self.reparameterise(mu, log_var)
        x_hat = self.decode(z)
        return x_hat, mu, log_var

    def compute_loss(
        self, x: torch.Tensor, x_hat: torch.Tensor,
        mu: torch.Tensor, log_var: torch.Tensor,
    ) -> VAELoss:
        """Compute the β-VAE loss.

        Parameters
        ----------
        x : torch.Tensor
            Original input, shape ``(batch, seq_len, input_size)`` or
            ``(batch, input_size)``.
        x_hat : torch.Tensor
            Reconstructed output, shape ``(batch, seq_len, input_size)``.
        mu, log_var : torch.Tensor
            Latent parameters.

        Returns
        -------
        VAELoss
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)

        if self.reconstruction_loss == "mse":
            recon = F.mse_loss(x_hat, x, reduction="mean")
        else:  # bce
            recon = F.binary_cross_entropy(
                torch.sigmoid(x_hat), torch.sigmoid(x), reduction="mean"
            )

        # KL divergence: -0.5 * mean(1 + log_var - mu^2 - exp(log_var))
        kl = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

        total = recon + self.beta * kl
        return VAELoss(total=total, reconstruction=recon.item(), kl=kl.item())

    # ── Anomaly scoring ────────────────────────────────────────────────────────

    @torch.no_grad()
    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Compute per-sample reconstruction error.

        Parameters
        ----------
        X : np.ndarray
            Shape ``(n_samples, input_size)`` or
            ``(n_samples, seq_len, input_size)``.

        Returns
        -------
        np.ndarray
            Shape ``(n_samples,)`` — MSE per sample.
        """
        self.eval()
        device = next(self.parameters()).device
        X_t = torch.tensor(X, dtype=torch.float32, device=device)
        if X_t.dim() == 2:
            X_t = X_t.unsqueeze(1)

        mu, log_var = self.encoder(X_t)
        z = mu  # deterministic at inference
        x_hat = self.decoder(z)

        # MSE per sample: mean over (seq_len, features)
        errors = ((X_t - x_hat) ** 2).mean(dim=(1, 2))
        return errors.cpu().numpy()

    @torch.no_grad()
    def detect(self, X: np.ndarray) -> list[AnomalyResult]:
        """Run anomaly detection on a batch of samples.

        Parameters
        ----------
        X : np.ndarray
            Shape ``(n_samples, input_size)``.

        Returns
        -------
        list[AnomalyResult]

        Raises
        ------
        RuntimeError
            If the threshold has not been calibrated yet.
        """
        if np.isnan(self._threshold):
            raise RuntimeError(
                "Anomaly threshold not calibrated. Call VAETrainer.calibrate_threshold() "
                "on the validation set before calling detect()."
            )
        scores = self.anomaly_scores(X)
        return [
            AnomalyResult(
                score=float(s),
                threshold=self._threshold,
                is_anomaly=bool(s >= self._threshold),
            )
            for s in scores
        ]

    def set_threshold(self, threshold: float, method: str = "manual") -> None:
        """Set the anomaly threshold explicitly."""
        self._threshold = threshold
        self._threshold_method = method
        log.info("Threshold set", extra={"threshold": threshold, "method": method})

    @property
    def threshold(self) -> float:
        return self._threshold

    # ── Serialisation ──────────────────────────────────────────────────────────

    def save_config(self, path: str | Path) -> None:
        """Save model configuration to JSON (excludes weights)."""
        config = {
            "input_size": self.input_size,
            "seq_len": self.seq_len,
            "beta": self.beta,
            "reconstruction_loss": self.reconstruction_loss,
            "threshold": self._threshold,
            "threshold_method": self._threshold_method,
        }
        Path(path).write_text(json.dumps(config, indent=2))

    @classmethod
    def from_config(cls, path: str | Path) -> "LSTMVAE":
        """Reconstruct model from a saved config (weights must be loaded separately)."""
        config = json.loads(Path(path).read_text())
        model = cls(
            input_size=config["input_size"],
            seq_len=config["seq_len"],
            beta=config["beta"],
            reconstruction_loss=config["reconstruction_loss"],
        )
        model._threshold = config.get("threshold", float("nan"))
        model._threshold_method = config.get("threshold_method", "unknown")
        return model


# ═══════════════════════════════════════════════════════════════════════════════
# Trainer
# ═══════════════════════════════════════════════════════════════════════════════

class VAETrainer:
    """Training manager for the LSTM-VAE.

    Handles:
    * Training loop with mini-batches
    * Validation loss tracking
    * Early stopping with best-weight restoration
    * Anomaly threshold calibration (Youden's J on validation set)
    * Checkpoint save/load

    Parameters
    ----------
    model : LSTMVAE
        The VAE model to train.
    lr : float
        Learning rate.
    weight_decay : float
        Adam L2 regularisation.
    gradient_clip : float | None
        Max gradient norm for clipping.  ``None`` disables clipping.
    device : str | torch.device
        Training device.
    """

    def __init__(
        self,
        model: LSTMVAE,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        gradient_clip: float | None = 1.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model
        self.lr = lr
        self.gradient_clip = gradient_clip
        self.device = torch.device(device) if isinstance(device, str) else device
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.history: dict[str, list[float]] = {
            "train_loss": [], "train_recon": [], "train_kl": [],
            "val_loss": [],
        }

    # ── Training ───────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train_normal: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 256,
        patience: int = 10,
        calibrate_threshold: bool = True,
        threshold_method: str = "youden",
        checkpoint_path: str | Path | None = None,
        noise_multiplier: float = 0.0,
        max_grad_norm: float = 1.0,
    ) -> dict[str, list[float]]:
        """Train the VAE and optionally calibrate the anomaly threshold.

        The model is trained **exclusively on normal (benign) samples** from
        ``X_train_normal``.  Attack samples must be filtered out before
        calling this method.

        Parameters
        ----------
        X_train_normal : np.ndarray
            Normal traffic samples only, shape ``(n_normal, input_size)``.
        X_val : np.ndarray
            Full validation set (normal + attack) for loss monitoring.
        y_val : np.ndarray
            Validation labels (0=normal, 1=attack) for threshold calibration.
        epochs : int
            Maximum training epochs.
        batch_size : int
            Mini-batch size.
        patience : int
            Early-stopping patience (in epochs without val-loss improvement).
        calibrate_threshold : bool
            If True, call ``calibrate_threshold()`` at the end of training.
        threshold_method : str
            ``"youden"`` | ``"percentile"`` | ``"f1_optimal"``.
        checkpoint_path : str | Path | None
            If provided, save the best checkpoint here.

        Returns
        -------
        dict[str, list[float]]
            Training history with keys: train_loss, train_recon, train_kl, val_loss.
        """
        X_t = torch.tensor(X_train_normal, dtype=torch.float32, device=self.device)
        X_v = torch.tensor(X_val, dtype=torch.float32, device=self.device)

        best_val_loss = float("inf")
        best_state: dict | None = None
        no_improve = 0
        t_start = time.perf_counter()

        log.info(
            "LSTM-VAE training started",
            extra={
                "n_train_normal": len(X_train_normal),
                "n_val": len(X_val),
                "epochs": epochs,
                "batch_size": batch_size,
                "patience": patience,
            },
        )

        for epoch in range(1, epochs + 1):
            self.model.train()
            perm = torch.randperm(len(X_t), device=self.device)
            X_shuf = X_t[perm]

            epoch_loss = epoch_recon = epoch_kl = 0.0
            n_batches = 0

            for i in range(0, len(X_shuf), batch_size):
                xb = X_shuf[i : i + batch_size]
                if noise_multiplier > 0.0:
                    from src.privacy.differential_privacy import dp_sgd_step

                    def vae_loss_fn(p_dict, x):
                        if p_dict is not None:
                            from torch.func import functional_call
                            x_h, m, lv = functional_call(self.model, p_dict, (x,))
                        else:
                            x_h, m, lv = self.model(x)
                        return self.model.compute_loss(x, x_h, m, lv).total

                    batch_loss = dp_sgd_step(
                        model=self.model,
                        optimizer=self.optimizer,
                        loss_fn=vae_loss_fn,
                        batch_data=xb,
                        max_grad_norm=max_grad_norm,
                        noise_multiplier=noise_multiplier,
                        device=self.device,
                    )
                    epoch_loss += batch_loss
                    with torch.no_grad():
                        x_hat, mu, log_var = self.model(xb)
                        l_obj = self.model.compute_loss(xb, x_hat, mu, log_var)
                        epoch_recon += l_obj.reconstruction
                        epoch_kl += l_obj.kl
                else:
                    self.optimizer.zero_grad()
                    x_hat, mu, log_var = self.model(xb)
                    loss_obj = self.model.compute_loss(xb, x_hat, mu, log_var)
                    loss_obj.total.backward()

                    clip_norm = max_grad_norm if max_grad_norm > 0.0 else self.gradient_clip
                    if clip_norm is not None:
                        nn.utils.clip_grad_norm_(self.model.parameters(), clip_norm)

                    self.optimizer.step()

                    epoch_loss += loss_obj.total.item()
                    epoch_recon += loss_obj.reconstruction
                    epoch_kl += loss_obj.kl
                n_batches += 1

            avg_train = epoch_loss / max(n_batches, 1)
            avg_recon = epoch_recon / max(n_batches, 1)
            avg_kl = epoch_kl / max(n_batches, 1)

            # Validation loss (on full val set, deterministic)
            avg_val = self._val_loss(X_v)

            self.history["train_loss"].append(avg_train)
            self.history["train_recon"].append(avg_recon)
            self.history["train_kl"].append(avg_kl)
            self.history["val_loss"].append(avg_val)

            if avg_val < best_val_loss - 1e-6:
                best_val_loss = avg_val
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if epoch % 10 == 0 or epoch == 1:
                log.info(
                    "Epoch",
                    extra={
                        "epoch": epoch,
                        "train_loss": round(avg_train, 5),
                        "recon": round(avg_recon, 5),
                        "kl": round(avg_kl, 5),
                        "val_loss": round(avg_val, 5),
                    },
                )

            if no_improve >= patience:
                log.info("Early stopping", extra={"epoch": epoch, "best_val": round(best_val_loss, 5)})
                break

        # Restore best weights
        if best_state is not None:
            self.model.load_state_dict(best_state)

        elapsed = time.perf_counter() - t_start
        log.info(
            "LSTM-VAE training complete",
            extra={"elapsed_s": round(elapsed, 2), "best_val_loss": round(best_val_loss, 5)},
        )

        # Calibrate anomaly threshold
        if calibrate_threshold:
            self.calibrate_threshold(X_val, y_val, method=threshold_method)

        # Save checkpoint
        if checkpoint_path is not None:
            self._save(checkpoint_path, best_val_loss)

        return self.history

    def _val_loss(self, X_v: torch.Tensor) -> float:
        """Compute average VAE loss on the validation tensor (no grad)."""
        self.model.eval()
        with torch.no_grad():
            x_hat, mu, log_var = self.model(X_v)
            loss_obj = self.model.compute_loss(X_v, x_hat, mu, log_var)
        return loss_obj.total.item()

    # ── Threshold calibration ──────────────────────────────────────────────────

    def calibrate_threshold(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        method: str = "youden",
        percentile: float = 95.0,
    ) -> float:
        """Calibrate the anomaly detection threshold using the validation set.

        The test set is **never** used here.

        Parameters
        ----------
        X_val : np.ndarray
            Validation features (normal + attack), shape ``(n, input_size)``.
        y_val : np.ndarray
            Binary labels: 0 = normal, 1 = attack.
        method : str
            ``"youden"``      — Youden's J statistic (maximises TPR - FPR).
            ``"percentile"``  — threshold at given percentile of normal scores.
            ``"f1_optimal"``  — threshold that maximises validation F1.
        percentile : float
            Used only when ``method="percentile"``.

        Returns
        -------
        float
            The selected threshold.
        """
        from sklearn.metrics import roc_curve, f1_score

        scores = self.model.anomaly_scores(X_val)

        if method == "youden":
            fpr_arr, tpr_arr, thresholds = roc_curve(y_val, scores, pos_label=1)
            # Youden's J = TPR - FPR; maximise
            j_scores = tpr_arr - fpr_arr
            best_idx = int(np.argmax(j_scores))
            threshold = float(thresholds[best_idx])

        elif method == "percentile":
            normal_scores = scores[y_val == 0]
            threshold = float(np.percentile(normal_scores, percentile))

        elif method == "f1_optimal":
            # Grid search over candidate thresholds
            candidates = np.linspace(scores.min(), scores.max(), 300)
            best_f1, best_t = 0.0, candidates[0]
            for t in candidates:
                preds = (scores >= t).astype(int)
                f1 = f1_score(y_val, preds, zero_division=0)
                if f1 > best_f1:
                    best_f1, best_t = f1, t
            threshold = float(best_t)

        else:
            raise ValueError(f"Unknown threshold method: {method!r}")

        self.model.set_threshold(threshold, method=method)
        log.info(
            "Threshold calibrated",
            extra={
                "method": method,
                "threshold": round(threshold, 6),
                "val_attack_rate": round(float(y_val.mean()), 3),
            },
        )
        return threshold

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def _save(self, path: str | Path, val_loss: float) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "threshold": self.model.threshold,
                "threshold_method": self.model._threshold_method,
                "val_loss": val_loss,
                "history": self.history,
            },
            save_path,
        )
        log.info("VAE checkpoint saved", extra={"path": str(save_path)})

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        model: LSTMVAE,
        device: str | torch.device = "cpu",
    ) -> "VAETrainer":
        """Load a saved checkpoint into ``model`` and return a trainer."""
        payload = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        model._threshold = payload.get("threshold", float("nan"))
        model._threshold_method = payload.get("threshold_method", "unknown")

        trainer = cls(model, device=device)
        trainer.optimizer.load_state_dict(payload["optimizer_state_dict"])
        trainer.history = payload.get("history", trainer.history)
        log.info("VAE checkpoint loaded", extra={"path": str(path)})
        return trainer


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience: full evaluation of a trained VAE
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_vae(
    model: LSTMVAE,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a trained LSTM-VAE on the test set.

    Parameters
    ----------
    model : LSTMVAE
        Trained model with calibrated threshold.
    X_test : np.ndarray
        Test features.
    y_test : np.ndarray
        Binary test labels.

    Returns
    -------
    dict
        All standard metrics plus the anomaly score distribution.
    """
    from src.evaluation.metrics import compute_metrics

    scores = model.anomaly_scores(X_test)
    preds = (scores >= model.threshold).astype(int)
    metrics = compute_metrics(y_test, preds, y_proba=scores)
    metrics["threshold"] = model.threshold
    metrics["threshold_method"] = model._threshold_method
    metrics["mean_score_normal"] = float(scores[y_test == 0].mean())
    metrics["mean_score_attack"] = float(scores[y_test == 1].mean()) if (y_test == 1).any() else float("nan")
    return metrics
