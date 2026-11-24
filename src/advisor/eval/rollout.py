"""Policy evaluation rollouts shared by training and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from advisor.eval.metrics import PerformanceMetrics, calculate_metrics

if TYPE_CHECKING:
    # Only annotations need the environment; importing it at runtime would
    # make ``advisor.eval`` (and so ``advisor.ledger``) load gymnasium.
    from advisor.env import CryptoAllocEnv


class ActionPolicy(Protocol):
    num_timesteps: int

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> tuple[np.ndarray | np.int64, object]: ...


@dataclass(frozen=True)
class PolicyRollout:
    daily_returns: np.ndarray
    turnover: np.ndarray
    costs: np.ndarray
    weights: np.ndarray
    observations: np.ndarray


def rollout_policy(
    model: ActionPolicy, env: CryptoAllocEnv, *, seed: int = 0
) -> PolicyRollout:
    """Run one deterministic episode and collect its daily portfolio data."""
    observation, _ = env.reset(seed=seed)
    returns: list[float] = []
    turnovers: list[float] = []
    costs: list[float] = []
    weights: list[np.ndarray] = []
    observations: list[np.ndarray] = []
    terminated = False
    truncated = False
    while not (terminated or truncated):
        observations.append(observation.copy())
        action, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, truncated, info = env.step(
            np.int64(np.asarray(action).item())
        )
        returns.append(_info_number(info, "portfolio_return"))
        turnovers.append(_info_number(info, "turnover"))
        costs.append(
            _info_number(info, "fee") + _info_number(info, "slippage")
        )
        weights.append(np.asarray(info["weights"], dtype=float))

    return PolicyRollout(
        daily_returns=np.asarray(returns),
        turnover=np.asarray(turnovers),
        costs=np.asarray(costs),
        weights=np.asarray(weights),
        observations=np.asarray(observations),
    )


def evaluate_policy(
    model: ActionPolicy, env: CryptoAllocEnv, *, seed: int = 0
) -> PerformanceMetrics:
    """Run one deterministic episode and calculate its shared metrics."""
    rollout = rollout_policy(model, env, seed=seed)
    return calculate_metrics(
        rollout.daily_returns,
        rollout.turnover,
        rollout.costs,
        rollout.weights,
    )


def _info_number(info: dict[str, object], key: str) -> float:
    value = info[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"environment {key} must be numeric")
    return float(value)
