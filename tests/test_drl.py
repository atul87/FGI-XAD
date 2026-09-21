"""
tests/test_drl.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Milestone 7: Autonomous DRL Cyber-Defense.

Run fast smoke tests only:
    pytest -m smoke tests/test_drl.py -v

Full suite:
    pytest tests/test_drl.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from src.drl.environment import CyberDefenseEnv
from src.drl.actions import ACTION_MAP, NUM_ACTIONS
from src.drl.agents import DQNAgent, ReplayBuffer


@pytest.fixture(scope="module")
def drl_dataset():
    """Synthetic dataset & scores for DRL tests."""
    rng = np.random.default_rng(42)
    n_samples, n_feat = 100, 10
    X_data = rng.normal(0.0, 1.0, (n_samples, n_feat)).astype(np.float32)
    y_labels = np.array([0] * 80 + [1] * 20, dtype=np.int64)
    scores = rng.uniform(0.1, 5.0, size=n_samples).astype(np.float32)
    shap_vectors = rng.normal(0.0, 0.5, (n_samples, 5)).astype(np.float32)
    threshold = 2.5
    return X_data, y_labels, scores, threshold, shap_vectors


class TestCyberDefenseEnv:
    @pytest.mark.unit
    def test_env_observation_and_action_space(self, drl_dataset):
        X_data, y_labels, scores, threshold, shap_vectors = drl_dataset
        env = CyberDefenseEnv(X_data, y_labels, scores, threshold, shap_vectors)

        # state_dim = 1 (score) + 1 (ratio) + 5 (shap) + 1 (load) = 8
        assert env.observation_space.shape == (8,)
        assert env.action_space.n == 5

    @pytest.mark.smoke
    def test_env_reset_and_step(self, drl_dataset):
        X_data, y_labels, scores, threshold, shap_vectors = drl_dataset
        env = CyberDefenseEnv(X_data, y_labels, scores, threshold, shap_vectors, max_steps=10)

        obs, info = env.reset(seed=42)
        assert obs.shape == (8,)
        assert "sample_idx" in info

        next_obs, reward, terminated, truncated, info = env.step(action=1)
        assert next_obs.shape == (8,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert "action_name" in info
        assert info["action_name"] == "RATE_LIMIT"

    @pytest.mark.unit
    def test_env_rewards(self, drl_dataset):
        X_data, y_labels, scores, threshold, shap_vectors = drl_dataset
        env = CyberDefenseEnv(X_data, y_labels, scores, threshold, shap_vectors)

        # Force current_idx to an attack sample
        env.reset(seed=42)
        env.current_idx = 85  # attack sample (y=1)

        # Action 3 (BLOCK_IP): True Positive mitigation
        _, reward_tp, _, _, _ = env.step(action=3)
        # Reward = 10.0 - cost(1.5) = 8.5
        assert reward_tp == pytest.approx(8.5)


class TestDQNAgent:
    @pytest.mark.unit
    def test_replay_buffer(self):
        buf = ReplayBuffer(capacity=100)
        s1 = np.ones(5, dtype=np.float32)
        s2 = np.zeros(5, dtype=np.float32)

        buf.push(s1, 1, 1.0, s2, False)
        assert len(buf) == 1

        states, actions, rewards, next_states, dones = buf.sample(1)
        assert states.shape == (1, 5)
        assert actions[0] == 1
        assert rewards[0] == 1.0

    @pytest.mark.smoke
    def test_agent_action_selection_and_update(self, drl_dataset):
        X_data, y_labels, scores, threshold, shap_vectors = drl_dataset
        env = CyberDefenseEnv(X_data, y_labels, scores, threshold, shap_vectors, max_steps=20)
        agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_space.n, batch_size=4)

        state, _ = env.reset(seed=42)
        action = agent.select_action(state, evaluate=False)
        assert action in range(5)

        for _ in range(10):
            next_state, reward, done, _, _ = env.step(action)
            agent.memory.push(state, action, reward, next_state, done)
            agent.step_update()
            state = next_state
            if done:
                break

        assert agent.total_steps > 0

    @pytest.mark.unit
    def test_agent_save_load(self, tmp_path):
        agent1 = DQNAgent(state_dim=8, action_dim=5)
        ckpt = tmp_path / "agent.pt"
        agent1.save(ckpt)
        assert ckpt.exists()

        agent2 = DQNAgent(state_dim=8, action_dim=5)
        agent2.load(ckpt)

        for p1, p2 in zip(agent1.q_net.parameters(), agent2.q_net.parameters()):
            assert (p1 == p2).all()
