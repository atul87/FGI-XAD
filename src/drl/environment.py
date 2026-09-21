"""
src/drl/environment.py
─────────────────────────────────────────────────────────────────────────────
Gymnasium Environment for Autonomous Cyber-Defense (CyberDefenseEnv).

The central integration point of FGI-XAD:
  Anomalies detected by LSTM-VAE are analyzed by SHAP, producing XAI feature
  attribution state vectors that guide the DRL agent to select optimal
  mitigation actions.

State Space:
  [anomaly_score, recon_error_ratio, XAI_shap_attributions (K-dim), system_load]

Action Space (Discrete 5):
  0: PASS             (No action — allow traffic)
  1: RATE_LIMIT       (Throttle connection / bandwidth)
  2: REAUTHENTICATE   (Trigger multi-factor re-authentication)
  3: BLOCK_IP         (Block offending IP address)
  4: ISOLATE_SUBNET   (Isolate affected network node / client)

Reward Function:
  - True Positive Mitigation : +10.0 - action_cost
  - False Negative (Undetected attack allowed) : -15.0
  - False Positive (Benign traffic blocked/throttled) : -5.0 - action_cost
  - True Negative (Benign traffic allowed) : +2.0
"""

from __future__ import annotations

import logging
from typing import Any, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.drl.actions import ACTION_MAP, ACTION_NAMES, NUM_ACTIONS

log = logging.getLogger(__name__)


class CyberDefenseEnv(gym.Env):
    """Gymnasium Environment for XAI-guided autonomous cyber-defense.

    Parameters
    ----------
    X_data : np.ndarray
        Traffic feature dataset, shape ``(n_samples, n_features)``.
    y_labels : np.ndarray
        Ground-truth labels (0 = normal, 1 = attack).
    anomaly_scores : np.ndarray
        Reconstruction error scores from LSTM-VAE.
    threshold : float
        Anomaly detection threshold.
    shap_vectors : np.ndarray | None
        SHAP feature attribution matrix, shape ``(n_samples, top_k_features)``.
    max_steps : int
        Maximum steps per episode.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        X_data: np.ndarray,
        y_labels: np.ndarray,
        anomaly_scores: np.ndarray,
        threshold: float,
        shap_vectors: np.ndarray | None = None,
        max_steps: int = 200,
    ) -> None:
        super().__init__()
        self.X_data = X_data
        self.y_labels = y_labels
        self.anomaly_scores = anomaly_scores
        self.threshold = threshold
        self.max_steps = max_steps
        self.n_samples = len(X_data)

        # Build default zero SHAP vectors if not provided
        if shap_vectors is not None:
            self.shap_vectors = shap_vectors
        else:
            self.shap_vectors = np.zeros((self.n_samples, min(10, X_data.shape[1])))

        self.k_shap = self.shap_vectors.shape[1]

        # State size: [anomaly_score, recon_ratio, SHAP_features (k), system_load]
        self.state_dim = 1 + 1 + self.k_shap + 1

        # Gymnasium spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(ACTION_MAP))

        self.current_step = 0
        self.current_idx = 0

    def _get_obs(self, idx: int) -> np.ndarray:
        """Construct state observation for dataset index `idx`."""
        score = float(self.anomaly_scores[idx])
        ratio = float(score / (self.threshold + 1e-8))
        shap_feat = self.shap_vectors[idx]
        sys_load = float(np.sin(idx / 10.0) * 0.2 + 0.5)  # Simulated fluctuating system load [0.3, 0.7]

        obs = np.hstack([[score, ratio], shap_feat, [sys_load]]).astype(np.float32)
        return obs

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> Tuple[np.ndarray, dict[str, Any]]:
        """Reset environment to start a new episode."""
        super().reset(seed=seed)
        self.current_step = 0
        # Random starting sample index
        self.current_idx = self.np_random.integers(0, self.n_samples)

        obs = self._get_obs(self.current_idx)
        info = {"sample_idx": self.current_idx, "true_label": int(self.y_labels[self.current_idx])}
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute defense action and compute detector-aware reward.

        The reward incorporates whether the anomaly detector flagged the sample,
        providing stronger signal when the agent acts in concert with the detector.
        """
        action_name, cost = ACTION_MAP[action]
        true_label = int(self.y_labels[self.current_idx])
        score = float(self.anomaly_scores[self.current_idx])
        is_flagged_anomaly = bool(score >= self.threshold)

        reward = 0.0

        if true_label == 1:
            # --- ATTACK TRAFFIC ---
            if action in (1, 2, 3, 4):
                if is_flagged_anomaly:
                    # Detector flagged + agent mitigated: strongest TP reward
                    reward = 10.0 - cost
                else:
                    # Detector missed but agent still mitigated (via SHAP/intuition):
                    # moderate reward — the agent caught what the detector missed
                    reward = 6.0 - cost
            else:
                # False Negative: Agent allowed attack to PASS
                if is_flagged_anomaly:
                    # Detector flagged but agent ignored: worse penalty
                    reward = -18.0
                else:
                    # Both detector and agent missed: standard FN penalty
                    reward = -15.0
        else:
            # --- BENIGN TRAFFIC ---
            if action == 0:
                # True Negative: Agent correctly allowed benign traffic
                reward = +2.0
            else:
                # False Positive: Agent unnecessarily disrupted benign traffic
                if is_flagged_anomaly:
                    # Detector false alarm misled the agent: reduced penalty
                    reward = -3.0 - cost
                else:
                    # Agent disrupted despite no detector flag: full penalty
                    reward = -5.0 - cost

        self.current_step += 1
        self.current_idx = (self.current_idx + 1) % self.n_samples

        terminated = self.current_step >= self.max_steps
        truncated = False

        obs = self._get_obs(self.current_idx)
        info = {
            "action_name": action_name,
            "action_cost": cost,
            "true_label": true_label,
            "is_flagged_anomaly": is_flagged_anomaly,
            "anomaly_score": score,
            "reward": reward,
        }

        return obs, reward, terminated, truncated, info
