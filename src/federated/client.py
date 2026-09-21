"""
src/federated/client.py
─────────────────────────────────────────────────────────────────────────────
Flower NumPyClient implementation for FGI-XAD federated clients.

Handles:
- Parameter extraction/injection from/to PyTorch models
- Local training on client data partition
- Local evaluation on client validation/test partition
- Compatibility with both LSTM-VAE and PyTorch baseline classifiers
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import flwr as fl

from src.models.lstm_vae import LSTMVAE, VAETrainer

log = logging.getLogger(__name__)


def get_model_parameters(model: torch.nn.Module) -> list[np.ndarray]:
    """Extract PyTorch model state_dict parameters as a list of NumPy arrays."""
    return [val.cpu().numpy() for val in model.state_dict().values()]


def set_model_parameters(model: torch.nn.Module, parameters: list[np.ndarray]) -> None:
    """Set PyTorch model parameters from a list of NumPy arrays."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = {
        k: torch.tensor(v, device=next(model.parameters()).device)
        for k, v in params_dict
    }
    model.load_state_dict(state_dict, strict=True)


class FGIClient(fl.client.NumPyClient):
    """Flower NumPyClient for FGI-XAD client training.

    Parameters
    ----------
    client_id : int | str
        Client identification.
    model : LSTMVAE
        Local VAE model instance.
    X_train : np.ndarray
        Client training data split.
    y_train : np.ndarray
        Client training labels split.
    X_val : np.ndarray | None
        Client validation data split.
    y_val : np.ndarray | None
        Client validation labels split.
    local_epochs : int
        Number of local training epochs per federated round.
    batch_size : int
        Local mini-batch size.
    lr : float
        Learning rate.
    device : str | torch.device
        Hardware device for training.
    """

    def __init__(
        self,
        client_id: int | str,
        model: LSTMVAE,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        local_epochs: int = 5,
        batch_size: int = 256,
        lr: float = 1e-3,
        noise_multiplier: float = 0.0,
        max_grad_norm: float = 1.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.client_id = client_id
        self.model = model
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device) if isinstance(device, str) else device

        # For VAE, train ONLY on normal traffic (y == 0)
        if (y_train == 0).any():
            self.X_train_normal = X_train[y_train == 0]
        else:
            # Fallback if partition happens to contain no normal samples
            self.X_train_normal = X_train

    def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
        """Return local model parameters as list of NumPy arrays."""
        return get_model_parameters(self.model)

    def fit(
        self, parameters: list[np.ndarray], config: dict[str, Any]
    ) -> tuple[list[np.ndarray], int, dict[str, Any]]:
        """Train local model parameters on client partition.

        Parameters
        ----------
        parameters : list[np.ndarray]
            Global model parameters received from server.
        config : dict[str, Any]
            Instruction config from server (may contain local_epochs, etc.).

        Returns
        -------
        tuple: (updated_parameters, num_samples, metrics_dict)
        """
        set_model_parameters(self.model, parameters)

        epochs = config.get("local_epochs", self.local_epochs)
        lr = config.get("lr", self.lr)

        trainer = VAETrainer(self.model, lr=lr, device=self.device)

        # Execute local training
        history = trainer.fit(
            X_train_normal=self.X_train_normal,
            X_val=self.X_val if self.X_val is not None else self.X_train_normal,
            y_val=self.y_val if self.y_val is not None else np.zeros(len(self.X_train_normal)),
            epochs=epochs,
            batch_size=self.batch_size,
            patience=epochs,  # Do not early stop during short FL rounds
            calibrate_threshold=False,
            noise_multiplier=config.get("noise_multiplier", self.noise_multiplier),
            max_grad_norm=config.get("max_grad_norm", self.max_grad_norm),
        )

        updated_params = get_model_parameters(self.model)
        num_samples = len(self.X_train_normal)

        metrics = {
            "client_id": str(self.client_id),
            "train_loss": history["train_loss"][-1] if history["train_loss"] else 0.0,
            "train_recon": history["train_recon"][-1] if history["train_recon"] else 0.0,
            "train_kl": history["train_kl"][-1] if history["train_kl"] else 0.0,
            "val_loss": history["val_loss"][-1] if history["val_loss"] else 0.0,
        }

        return updated_params, num_samples, metrics

    def evaluate(
        self, parameters: list[np.ndarray], config: dict[str, Any]
    ) -> tuple[float, int, dict[str, Any]]:
        """Evaluate model on local validation/test split.

        Parameters
        ----------
        parameters : list[np.ndarray]
            Global model parameters received from server.
        config : dict[str, Any]

        Returns
        -------
        tuple: (loss, num_samples, metrics_dict)
        """
        set_model_parameters(self.model, parameters)

        if self.X_val is None or self.y_val is None:
            X_eval, y_eval = self.X_train, self.y_train
        else:
            X_eval, y_eval = self.X_val, self.y_val

        scores = self.model.anomaly_scores(X_eval)
        loss = float(scores.mean())
        num_samples = len(X_eval)

        metrics = {
            "mean_score": float(scores.mean()),
            "std_score": float(scores.std()),
        }

        return loss, num_samples, metrics
