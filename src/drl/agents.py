"""
src/drl/agents.py
─────────────────────────────────────────────────────────────────────────────
Deep Reinforcement Learning (DRL) Agents for FGI-XAD:
  1. DQNAgent — Deep Q-Network with Experience Replay & Target Network
  2. PPOAgent — Proximal Policy Optimization (Actor-Critic)

Features:
- PyTorch implementation
- Action selection with exploration decay
- Model save/load checkpointing
- Training metrics tracking (reward history, Q-loss, policy loss)
"""

from __future__ import annotations

import random
import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.drl.actions import NUM_ACTIONS

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Experience Replay Buffer
# ═══════════════════════════════════════════════════════════════════════════════

class ReplayBuffer:
    """Experience Replay Buffer for DQN."""

    def __init__(self, capacity: int = 10_000) -> None:
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ═══════════════════════════════════════════════════════════════════════════════
# DQN Agent
# ═══════════════════════════════════════════════════════════════════════════════

class _QNetwork(nn.Module):
    """Deep Q-Network MLP."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    """Deep Q-Network Agent for autonomous cyber-defense.

    Parameters
    ----------
    state_dim : int
        Observation dimension.
    action_dim : int
        Number of discrete defense actions (5).
    lr : float
        Learning rate.
    gamma : float
        Discount factor.
    epsilon_start : float
        Initial exploration rate.
    epsilon_end : float
        Minimum exploration rate.
    epsilon_decay : float
        Exploration decay multiplier per step.
    target_update_freq : int
        Steps between target network parameter syncs.
    device : str | torch.device
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int = NUM_ACTIONS,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 10_000,
        batch_size: int = 64,
        target_update_freq: int = 100,
        device: str | torch.device = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = torch.device(device) if isinstance(device, str) else device

        self.q_net = _QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = _QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.memory = ReplayBuffer(capacity=buffer_capacity)

        self.total_steps = 0
        self.loss_history: list[float] = []

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """Select action using epsilon-greedy policy."""
        if not evaluate and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.q_net(state_t)
            return int(q_values.argmax(dim=1).item())

    def step_update(self) -> float | None:
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        s_t = torch.tensor(states, device=self.device)
        a_t = torch.tensor(actions, device=self.device).unsqueeze(1)
        r_t = torch.tensor(rewards, device=self.device).unsqueeze(1)
        ns_t = torch.tensor(next_states, device=self.device)
        d_t = torch.tensor(dones, device=self.device).unsqueeze(1)

        # Current Q values
        q_eval = self.q_net(s_t).gather(1, a_t)

        # Target Q values
        with torch.no_grad():
            q_next = self.target_net(ns_t).max(1, keepdim=True)[0]
            q_target = r_t + (1.0 - d_t) * self.gamma * q_next

        loss = F.mse_loss(q_eval, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.total_steps += 1

        # Target network update
        if self.total_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        loss_val = float(loss.item())
        self.loss_history.append(loss_val)
        return loss_val

    def save(self, path: str | Path) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "q_net_state": self.q_net.state_dict(),
                "epsilon": self.epsilon,
                "total_steps": self.total_steps,
            },
            save_path,
        )

    def load(self, path: str | Path) -> None:
        data = torch.load(path, map_location=self.device, weights_only=False)
        self.q_net.load_state_dict(data["q_net_state"])
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.epsilon = data.get("epsilon", self.epsilon_end)
        self.total_steps = data.get("total_steps", 0)


# ═══════════════════════════════════════════════════════════════════════════════
# PPO Agent (Actor-Critic)
# ═══════════════════════════════════════════════════════════════════════════════

class _ActorCritic(nn.Module):
    """Actor-Critic Network for PPO."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probs = self.actor(state)
        val = self.critic(state)
        return probs, val


class PPOAgent:
    """Proximal Policy Optimization (PPO) Agent."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = NUM_ACTIONS,
        lr: float = 3e-4,
        gamma: float = 0.99,
        clip_eps: float = 0.2,
        device: str | torch.device = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.device = torch.device(device) if isinstance(device, str) else device

        self.policy = _ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

    def select_action(self, state: np.ndarray) -> tuple[int, float, float]:
        """Select action according to policy distribution."""
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            probs, val = self.policy(state_t)

        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        return int(action.item()), float(log_prob.item()), float(val.item())
