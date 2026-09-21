"""
tests/test_action_consistency.py
─────────────────────────────────────────────────────────────────────────────
Verify that the DRL action space is consistent across all modules:
  - src/drl/actions.py (single source of truth)
  - src/drl/environment.py (Gymnasium env)
  - configs/drl.yaml (YAML configuration)
  - src/drl/agents.py (default action_dim)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.drl.actions import ACTION_MAP, ACTION_NAMES, NUM_ACTIONS
from src.drl.environment import CyberDefenseEnv


CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


@pytest.fixture
def drl_config() -> dict:
    """Load the DRL YAML configuration."""
    config_path = CONFIGS_DIR / "drl.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


@pytest.fixture
def env() -> CyberDefenseEnv:
    """Create a minimal CyberDefenseEnv for action space checks."""
    rng = np.random.default_rng(42)
    n, d = 50, 10
    return CyberDefenseEnv(
        X_data=rng.standard_normal((n, d)).astype(np.float32),
        y_labels=rng.integers(0, 2, size=n),
        anomaly_scores=rng.standard_normal(n).astype(np.float32),
        threshold=1.0,
        max_steps=10,
    )


class TestActionConsistency:
    """Ensure no action-space mismatch exists across the codebase."""

    def test_action_map_count_matches_num_actions(self):
        """ACTION_MAP length must equal NUM_ACTIONS."""
        assert len(ACTION_MAP) == NUM_ACTIONS

    def test_action_names_count_matches_num_actions(self):
        """ACTION_NAMES length must equal NUM_ACTIONS."""
        assert len(ACTION_NAMES) == NUM_ACTIONS

    def test_action_map_keys_are_contiguous(self):
        """ACTION_MAP keys must be 0..N-1 with no gaps."""
        assert sorted(ACTION_MAP.keys()) == list(range(NUM_ACTIONS))

    def test_env_action_space_matches(self, env):
        """Environment action_space.n must equal NUM_ACTIONS."""
        assert env.action_space.n == NUM_ACTIONS

    def test_config_action_count_matches(self, drl_config):
        """YAML config action list length must equal NUM_ACTIONS."""
        config_actions = drl_config["environment"]["actions"]
        assert len(config_actions) == NUM_ACTIONS, (
            f"Config defines {len(config_actions)} actions but "
            f"ACTION_MAP has {NUM_ACTIONS}"
        )

    def test_config_action_names_match(self, drl_config):
        """YAML config action names must match ACTION_NAMES."""
        config_actions = drl_config["environment"]["actions"]
        for i, (config_name, code_name) in enumerate(
            zip(config_actions, ACTION_NAMES)
        ):
            assert config_name.strip() == code_name, (
                f"Action {i}: config='{config_name}' vs code='{code_name}'"
            )

    def test_all_env_actions_are_valid(self, env):
        """Every action in the env's action space must be in ACTION_MAP."""
        obs, _ = env.reset(seed=42)
        for action_id in range(env.action_space.n):
            assert action_id in ACTION_MAP
            obs, reward, done, truncated, info = env.step(action_id)
            assert "action_name" in info
            assert info["action_name"] == ACTION_NAMES[action_id]
            if done or truncated:
                obs, _ = env.reset(seed=42)
