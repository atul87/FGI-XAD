"""
src/drl/actions.py
─────────────────────────────────────────────────────────────────────────────
Single source of truth for DRL action definitions in FGI-XAD.

All modules (environment, agents, configs, validation) must import from here
to prevent action-space mismatches.
"""

from __future__ import annotations

# Action ID → (human-readable name, disruption cost)
ACTION_MAP: dict[int, tuple[str, float]] = {
    0: ("PASS", 0.0),
    1: ("RATE_LIMIT", 0.5),
    2: ("REAUTHENTICATE", 1.0),
    3: ("BLOCK_IP", 1.5),
    4: ("ISOLATE_SUBNET", 3.0),
}

ACTION_NAMES: list[str] = [v[0] for v in ACTION_MAP.values()]
ACTION_COSTS: list[float] = [v[1] for v in ACTION_MAP.values()]
NUM_ACTIONS: int = len(ACTION_MAP)
