"""
src/federated/simulation.py
─────────────────────────────────────────────────────────────────────────────
Federated Learning simulation engine for FGI-XAD.

Runs synchronous multi-client federated training across N clients using a
robust, lightweight in-process loop with Flower Strategy aggregation.
Works seamlessly with both IID and Dirichlet Non-IID data partitions without
external Ray dependencies.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flwr.common import (
    FitRes,
    Status,
    Code,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)

from src.models.lstm_vae import LSTMVAE, evaluate_vae
from src.federated.client import FGIClient, get_model_parameters, set_model_parameters
from src.federated.server import FGIFedAvg
from src.data.partitioning import ClientPartition

log = logging.getLogger(__name__)


class _DummyClientProxy:
    """Lightweight ClientProxy for in-process Flower Strategy compatibility."""
    def __init__(self, cid: str) -> None:
        self.cid = cid


def run_federated_simulation(
    global_model: LSTMVAE,
    partitions: list[ClientPartition],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_rounds: int = 10,
    local_epochs: int = 2,
    batch_size: int = 256,
    lr: float = 1e-3,
    noise_multiplier: float = 0.0,
    max_grad_norm: float = 1.0,
    checkpoint_dir: str | Path | None = None,
    local_val_fraction: float = 0.15,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> tuple[LSTMVAE, dict[str, Any], dict[str, Any]]:
    """Run a multi-client federated training simulation.

    Parameters
    ----------
    global_model : LSTMVAE
        Initialized global model.
    partitions : list[ClientPartition]
        Data partition specifications per client (IID or Dirichlet).
    X_train, y_train : np.ndarray
        Full training dataset (client partition indices map into this).
    X_val, y_val : np.ndarray
        Server-held validation set used only for global evaluation and threshold calibration.
    X_test, y_test : np.ndarray
        Held-out test set for final evaluation.
    num_rounds : int
        Number of federated communication rounds.
    local_epochs : int
        Number of local training epochs per client per round.
    batch_size : int
        Local mini-batch size.
    lr : float
        Local learning rate.
    checkpoint_dir : str | Path | None
        Directory to save checkpoints.
    device : str | torch.device
        Training device.

    Returns
    -------
    tuple: (trained_global_model, fl_history_dict, test_metrics_dict)
    """
    num_clients = len(partitions)
    log.info(
        "Starting Federated Learning simulation",
        extra={
            "num_clients": num_clients,
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "partition_strategy": partitions[0].strategy if partitions else "unknown",
        },
    )

    # Initialize server strategy
    strategy = FGIFedAvg(
        global_model=global_model,
        X_val=X_val,
        y_val=y_val,
        checkpoint_dir=checkpoint_dir,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min(2, num_clients),
        min_evaluate_clients=min(2, num_clients),
        min_available_clients=num_clients,
    )

    # Instantiate local clients
    clients: list[FGIClient] = []
    for cid, part in enumerate(partitions):
        client_indices = np.asarray(part.indices, dtype=int)
        # Local validation is derived solely from this client's training allocation.
        # Server validation/test arrays are never provided to a client.
        rng = np.random.default_rng(seed + cid)
        perm = rng.permutation(len(client_indices))
        n_local_val = max(1, int(len(client_indices) * local_val_fraction))
        local_val_idx, local_train_idx = client_indices[perm[:n_local_val]], client_indices[perm[n_local_val:]]
        X_c, y_c = X_train[local_train_idx], y_train[local_train_idx]
        X_c_val, y_c_val = X_train[local_val_idx], y_train[local_val_idx]

        local_model = LSTMVAE(
            input_size=global_model.input_size,
            hidden_size=global_model.encoder.hidden_size,
            latent_size=global_model.encoder.fc_mu.out_features,
            seq_len=global_model.seq_len,
            num_layers=global_model.encoder.num_layers,
            beta=global_model.beta,
            reconstruction_loss=global_model.reconstruction_loss,
        ).to(device)

        client = FGIClient(
            client_id=cid,
            model=local_model,
            X_train=X_c,
            y_train=y_c,
            X_val=X_c_val,
            y_val=y_c_val,
            local_epochs=local_epochs,
            batch_size=batch_size,
            lr=lr,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            device=device,
        )
        clients.append(client)

    # Main federated training loop
    for server_round in range(1, num_rounds + 1):
        global_params = get_model_parameters(global_model)
        fit_results: list[tuple[Any, FitRes]] = []

        config = {
            "local_epochs": local_epochs,
            "lr": lr,
            "server_round": server_round,
            "noise_multiplier": noise_multiplier,
            "max_grad_norm": max_grad_norm,
        }

        for client in clients:
            updated_params, n_samples, metrics = client.fit(global_params, config)
            param_res = ndarrays_to_parameters(updated_params)
            fit_res = FitRes(
                status=Status(code=Code.OK, message="Success"),
                parameters=param_res,
                num_examples=n_samples,
                metrics=metrics,
            )
            proxy = _DummyClientProxy(str(client.client_id))
            fit_results.append((proxy, fit_res))

        # Aggregate updates at server
        strategy.aggregate_fit(server_round, fit_results, [])

    # Final server-side threshold calibration & test set evaluation
    from src.models.lstm_vae import VAETrainer
    trainer = VAETrainer(global_model, device=device)
    trainer.calibrate_threshold(X_val, y_val, method="youden")

    test_metrics = evaluate_vae(global_model, X_test, y_test)
    test_metrics["fl_rounds"] = num_rounds
    test_metrics["num_clients"] = num_clients
    test_metrics["partition_strategy"] = partitions[0].strategy if partitions else "unknown"
    test_metrics["server_test_shared_with_clients"] = False

    log.info(
        "Federated Learning simulation completed",
        extra={
            "test_accuracy": round(test_metrics.get("accuracy", 0.0), 4),
            "test_f1": round(test_metrics.get("f1", 0.0), 4),
            "test_roc_auc": round(test_metrics.get("roc_auc", 0.0), 4),
        },
    )

    return global_model, strategy.history, test_metrics
