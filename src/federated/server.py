"""
src/federated/server.py
─────────────────────────────────────────────────────────────────────────────
Custom Flower strategy and server utilities for FGI-XAD federated aggregation.

Features:
- FedAvg aggregation weighted by client dataset size
- Global model evaluation after each FL round on server-side validation data
- Metric aggregation across client fit/evaluate results
- Checkpoint saving for best global federated model
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import flwr as fl
from flwr.common import (
    EvaluateRes,
    FitRes,
    Parameters,
    Scalar,

    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

from src.models.lstm_vae import LSTMVAE, evaluate_vae
from src.federated.client import set_model_parameters, get_model_parameters

log = logging.getLogger(__name__)


def aggregate_weighted_metrics(
    results: list[tuple[ClientProxy, FitRes | EvaluateRes]]
) -> dict[str, float]:
    """Aggregate metrics returned by clients weighted by their sample counts."""
    total_samples = sum(res.num_examples for _, res in results)
    if total_samples == 0:
        return {}

    aggregated: dict[str, float] = {}
    metric_keys = set()
    for _, res in results:
        metric_keys.update(res.metrics.keys())

    for key in metric_keys:
        weighted_sum = 0.0
        for _, res in results:
            val = res.metrics.get(key, 0.0)
            if isinstance(val, (int, float)):
                weighted_sum += val * res.num_examples
        aggregated[key] = weighted_sum / total_samples

    return aggregated


class FGIFedAvg(fl.server.strategy.FedAvg):
    """Custom FedAvg Strategy with custom metric logging and checkpointing.

    Parameters
    ----------
    global_model : LSTMVAE
        Server-side VAE instance for tracking global model state.
    X_val : np.ndarray | None
        Server-side validation features for global evaluation.
    y_val : np.ndarray | None
        Server-side validation labels for threshold calibration / evaluation.
    checkpoint_dir : str | Path | None
        Directory to save global model checkpoints.
    min_fit_clients : int
        Minimum number of clients required to run fit round.
    min_evaluate_clients : int
        Minimum number of clients required to run evaluate round.
    min_available_clients : int
        Minimum total clients connected.
    fraction_fit : float
        Fraction of clients sampled per round for training.
    """

    def __init__(
        self,
        global_model: LSTMVAE,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        checkpoint_dir: str | Path | None = None,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_fit_clients: int = 2,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
        on_fit_config_fn: Callable[[int], dict[str, Scalar]] | None = None,
    ) -> None:
        initial_params = ndarrays_to_parameters(get_model_parameters(global_model))
        super().__init__(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            initial_parameters=initial_params,
            on_fit_config_fn=on_fit_config_fn,
        )
        self.global_model = global_model
        self.X_val = X_val
        self.y_val = y_val
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.history: dict[str, list[float]] = {
            "round": [],
            "val_loss": [],
            "val_f1": [],
            "val_auc": [],
        }
        self.best_val_loss = float("inf")

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        """Aggregate client model updates using standard FedAvg and run server-side eval."""
        aggregated_parameters, metrics = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated_parameters is not None:
            # Update global PyTorch model
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            set_model_parameters(self.global_model, ndarrays)

            # Client metrics summary
            client_metrics = aggregate_weighted_metrics(results)
            metrics.update(client_metrics)

            # Global evaluation on server-side validation set
            if self.X_val is not None and self.y_val is not None:
                # Calibrate threshold on server-side validation set
                scores_val = self.global_model.anomaly_scores(self.X_val)
                val_loss = float(scores_val.mean())

                # Calibrate threshold via Youden's J
                from src.models.lstm_vae import VAETrainer
                trainer = VAETrainer(self.global_model, device="cpu")
                trainer.calibrate_threshold(self.X_val, self.y_val, method="youden")

                val_metrics = evaluate_vae(self.global_model, self.X_val, self.y_val)
                val_f1 = float(val_metrics.get("f1", 0.0))
                val_auc = float(val_metrics.get("roc_auc", 0.0))

                self.history["round"].append(server_round)
                self.history["val_loss"].append(val_loss)
                self.history["val_f1"].append(val_f1)
                self.history["val_auc"].append(val_auc)

                metrics["val_loss"] = val_loss
                metrics["val_f1"] = val_f1
                metrics["val_auc"] = val_auc

                log.info(
                    f"FL Round {server_round} complete",
                    extra={
                        "val_loss": round(val_loss, 5),
                        "val_f1": round(val_f1, 4),
                        "threshold": round(self.global_model.threshold, 5),
                    },
                )

                # Save best checkpoint
                if val_loss < self.best_val_loss and self.checkpoint_dir:
                    self.best_val_loss = val_loss
                    ckpt_path = self.checkpoint_dir / "fed_lstm_vae_best.pt"
                    torch.save(
                        {
                            "model_state_dict": self.global_model.state_dict(),
                            "threshold": self.global_model.threshold,
                            "round": server_round,
                            "val_loss": val_loss,
                            "val_f1": val_f1,
                        },
                        ckpt_path,
                    )
                    log.info("Saved best FL checkpoint", extra={"path": str(ckpt_path)})

        return aggregated_parameters, metrics
