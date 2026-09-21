"""
src/pipeline.py
─────────────────────────────────────────────────────────────────────────────
Full FGI-XAD End-to-End Orchestrator Pipeline (FGIXADPipeline).

Integrates all 7 components into a single unified API:

  Raw Network Data
        │
  Preprocessor (clean → split → scale)
        │
  FeatureSelector (variance + mutual info)
        │
  Federated LSTM-VAE (Flower + FedAvg + DP-SGD)
        │
  Threshold Calibration (Youden's J on val set)
        │
  SHAP XAI Explainer (Feature Attributions)
        │
  Autonomous Cyber-Defense Agent (DQNAgent)
        │
  Mitigation Action Output (PASS / RATE_LIMIT / BLOCK_IP / etc.)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.preprocessing import Preprocessor
from src.data.feature_engineering import FeatureSelector
from src.data.partitioning import iid_partition
from src.models.lstm_vae import LSTMVAE, VAETrainer, evaluate_vae
from src.federated.simulation import run_federated_simulation
from src.privacy.differential_privacy import compute_dp_epsilon
from src.xai.shap_explainer import SHAPExplainer
from src.drl.environment import CyberDefenseEnv
from src.drl.actions import ACTION_MAP, ACTION_NAMES, NUM_ACTIONS
from src.drl.agents import DQNAgent

log = logging.getLogger(__name__)


@dataclass
class PipelinePrediction:
    """Output for a single network sample from the full FGI-XAD pipeline."""
    sample_id: int
    is_anomaly: bool
    anomaly_score: float
    threshold: float
    top_feature_drivers: list[tuple[str, float]]
    recommended_action: str
    action_id: int


class FGIXADPipeline:
    """Master FGI-XAD Pipeline orchestrator.

    Parameters
    ----------
    num_clients : int
        Number of simulated federated clients.
    fl_rounds : int
        Number of FL communication rounds.
    dp_noise_multiplier : float
        DP Gaussian noise multiplier σ.
    dp_max_grad_norm : float
        DP gradient clipping threshold C.
    top_k_features : int
        Number of top features to select.
    device : str | torch.device
    """

    def __init__(
        self,
        num_clients: int = 5,
        fl_rounds: int = 5,
        dp_noise_multiplier: float = 0.0,
        dp_max_grad_norm: float = 1.0,
        top_k_features: int = 25,
        seq_len: int = 1,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_clients = num_clients
        self.fl_rounds = fl_rounds
        self.dp_noise_multiplier = dp_noise_multiplier
        self.dp_max_grad_norm = dp_max_grad_norm
        self.top_k_features = top_k_features
        self.seq_len = seq_len
        self.device = torch.device(device) if isinstance(device, str) else device

        # Component instances
        self.preprocessor = Preprocessor(
            label_column="Label", benign_label="BENIGN", label_mode="binary"
        )
        self.feature_selector: FeatureSelector | None = None
        self.model: LSTMVAE | None = None
        self.explainer: SHAPExplainer | None = None
        self.drl_agent: DQNAgent | None = None

        self.is_fitted: bool = False

    def fit(
        self, df: pd.DataFrame, seed: int = 42, split_protocol: str = "random_stratified"
    ) -> "FGIXADPipeline":
        """Fit the entire FGI-XAD pipeline on raw dataframe.

        Use ``group_held_out`` for real CICIDS research runs. The default remains
        random stratification for synthetic/demo callers and backward compatibility.
        """
        log.info("Starting end-to-end FGI-XAD pipeline fit")

        # 1. Preprocessing
        X_train, y_train, X_val, y_val, X_test, y_test = self.preprocessor.fit_transform(
            df, seed=seed, split_protocol=split_protocol
        )

        # 2. Feature Selection
        self.feature_selector = FeatureSelector(
            method="variance_mutual_info",
            top_k=self.top_k_features,
            feature_names=self.preprocessor.feature_names,
        )
        X_train_s = self.feature_selector.fit_transform(X_train, y_train)
        X_val_s = self.feature_selector.transform(X_val)
        X_test_s = self.feature_selector.transform(X_test)

        input_size = X_train_s.shape[1]

        # 2b. Temporal Sliding Window Construction (when seq_len > 1)
        if self.seq_len > 1:
            from src.data.windowing import create_sliding_windows
            X_train_s, y_train = create_sliding_windows(X_train_s, y_train, seq_len=self.seq_len)
            X_val_s, y_val = create_sliding_windows(X_val_s, y_val, seq_len=self.seq_len)
            X_test_s, y_test = create_sliding_windows(X_test_s, y_test, seq_len=self.seq_len)
            log.info(
                f"Constructed sliding windows (seq_len={self.seq_len}): "
                f"train={X_train_s.shape}, val={X_val_s.shape}, test={X_test_s.shape}"
            )

        # 3. Federated Partitioning
        partitions = iid_partition(X_train_s, y_train, num_clients=self.num_clients, seed=seed)

        # 4. Federated LSTM-VAE Detector with DP
        self.model = LSTMVAE(
            input_size=input_size,
            hidden_size=128,
            latent_size=32,
            seq_len=self.seq_len,
        ).to(self.device)

        self.model, fl_history, fl_metrics = run_federated_simulation(
            global_model=self.model,
            partitions=partitions,
            X_train=X_train_s,
            y_train=y_train,
            X_val=X_val_s,
            y_val=y_val,
            X_test=X_test_s,
            y_test=y_test,
            num_rounds=self.fl_rounds,
            local_epochs=2,
            batch_size=256,
            noise_multiplier=self.dp_noise_multiplier,
            max_grad_norm=self.dp_max_grad_norm,
            device=self.device,
        )

        # 5. SHAP XAI Explainer
        X_train_normal = X_train_s[y_train == 0]
        self.explainer = SHAPExplainer(
            predict_fn=self.model.anomaly_scores,
            background_data=X_train_normal,
            feature_names=self.feature_selector.selected_names,
            n_background_samples=10,
        )

        # 6. DRL Cyber-Defense Environment & Agent
        # Use a bounded subset for DRL training to keep SHAP computation tractable.
        # Every sample in the subset gets its own genuine SHAP vector — no tiling.
        drl_subset_size = min(200, len(X_train_s))
        drl_X = X_train_s[:drl_subset_size]
        drl_y = y_train[:drl_subset_size]
        drl_scores = self.model.anomaly_scores(drl_X)

        drl_shap, _ = self.explainer.explain_dataset(drl_X, max_samples=drl_subset_size)

        env = CyberDefenseEnv(
            X_data=drl_X,
            y_labels=drl_y,
            anomaly_scores=drl_scores,
            threshold=self.model.threshold,
            shap_vectors=drl_shap,
            max_steps=min(100, drl_subset_size),
        )

        self.drl_agent = DQNAgent(
            state_dim=env.state_dim,
            action_dim=env.action_space.n,
            device=self.device,
        )

        # Fast training loop for DRL agent
        for ep in range(1, 15):
            state, _ = env.reset(seed=seed + ep)
            while True:
                action = self.drl_agent.select_action(state)
                next_state, reward, done, _, _ = env.step(action)
                self.drl_agent.memory.push(state, action, reward, next_state, done)
                self.drl_agent.step_update()
                state = next_state
                if done:
                    break

        self.is_fitted = True
        log.info("End-to-end FGI-XAD pipeline fitting completed")
        return self

    def predict_sample(self, sample_df: pd.DataFrame) -> list[PipelinePrediction]:
        """Predict anomalies and recommended defense actions for raw network data."""
        if not self.is_fitted or self.model is None or self.explainer is None or self.drl_agent is None:
            raise RuntimeError("Pipeline must be fitted before predict_sample().")

        # Clean & scale
        X_raw = self.preprocessor.transform(sample_df)
        X_sel = self.feature_selector.transform(X_raw)

        scores = self.model.anomaly_scores(X_sel)
        results: list[PipelinePrediction] = []

        for i in range(len(X_sel)):
            score = float(scores[i])
            is_anomaly = bool(score >= self.model.threshold)

            # XAI SHAP explanation
            exp = self.explainer.explain_instance(X_sel[i], top_k=3)
            drl_vec = self.explainer.generate_drl_state_features(X_sel[i], top_k=5)

            # DRL state
            ratio = float(score / (self.model.threshold + 1e-8))
            obs = np.hstack([[score, ratio], drl_vec[:5], [0.5]]).astype(np.float32)

            # State dimension padding/truncation to match agent
            if len(obs) < self.drl_agent.state_dim:
                obs = np.pad(obs, (0, self.drl_agent.state_dim - len(obs)))
            else:
                obs = obs[: self.drl_agent.state_dim]

            action_id = self.drl_agent.select_action(obs, evaluate=True)
            action_name, _ = ACTION_MAP[action_id]

            results.append(
                PipelinePrediction(
                    sample_id=i,
                    is_anomaly=is_anomaly,
                    anomaly_score=score,
                    threshold=self.model.threshold,
                    top_feature_drivers=exp["top_features"],
                    recommended_action=action_name,
                    action_id=action_id,
                )
            )

        return results
