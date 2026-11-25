"""Policy evaluation rollouts shared by training and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from advisor.eval.metrics import PerformanceMetrics, calculate_metrics

if TYPE_CHECKING:
    # Only annotations need the environment; importing it at runtime would
    # make advisor.eval (and so advisor.ledger) load gymnasium.
    from advisor.env import CryptoAllocEnv


class ActionPolicy(Protocol):
    """What a rollout needs from a policy; Stable-Baselines3 models fit it.

    num_timesteps is the number of training steps taken so far, which
    callers record next to an evaluation. predict maps one observation to
    a discrete action, and is called with deterministic=True so an
    evaluation does not depend on the policy's sampling.
    """

    num_timesteps: int

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> tuple[np.ndarray | np.int64, object]:
        """Return (action, state) for one observation."""


@dataclass(frozen=True)
class PolicyRollout:
    """Per-step data of one episode, with steps rows in every array.

    Row i is the i-th decision. daily_returns, turnover and
    costs are the net return, traded weight and fee plus slippage
    (fractions of portfolio value) of that step's fill and mark; weights
    has shape (steps, 2) and holds the risky [BTC, ETH] weights at the
    step's close; observations holds the observation the policy saw
    *before* choosing that step's action and actions the integer action
    (0 cash, 1 BTC, 2 ETH, 3 half and half) it chose.
    """

    daily_returns: np.ndarray
    turnover: np.ndarray
    costs: np.ndarray
    weights: np.ndarray
    observations: np.ndarray
    actions: np.ndarray


def rollout_policy(
    model: ActionPolicy, env: CryptoAllocEnv, *, seed: int = 0
) -> PolicyRollout:
    """Run one deterministic episode and collect its daily portfolio data.

    The environment is reset with seed, so a randomly starting
    environment begins at the same place for the same seed. The episode runs
    until the environment truncates or terminates. The observation after the
    last step is not recorded, since no action follows it.

    Raises:
        TypeError: If the environment reports a non-numeric return,
            turnover, fee or slippage.
    """
    observation, _ = env.reset(seed=seed)
    returns: list[float] = []
    turnovers: list[float] = []
    costs: list[float] = []
    weights: list[np.ndarray] = []
    observations: list[np.ndarray] = []
    actions: list[int] = []
    terminated = False
    truncated = False
    while not (terminated or truncated):
        # Copy: an environment may reuse its observation buffer between steps.
        observations.append(observation.copy())
        action, _ = model.predict(observation, deterministic=True)
        chosen = np.int64(np.asarray(action).item())
        actions.append(int(chosen))
        observation, _, terminated, truncated, info = env.step(chosen)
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
        actions=np.asarray(actions, dtype=np.int64),
    )


def rollout_metrics(rollout: PolicyRollout) -> PerformanceMetrics:
    """Return the shared metrics of a rollout's daily results.

    The same call scores the policy and the baselines (365-day year, after
    fees and slippage).
    """
    return calculate_metrics(
        rollout.daily_returns,
        rollout.turnover,
        rollout.costs,
        rollout.weights,
    )


def shares_from_counts(counts: np.ndarray) -> list[float]:
    """Return counts as fractions of their total (all zeros if empty)."""
    total = int(counts.sum())
    if total == 0:
        return [0.0] * len(counts)
    return (counts / total).tolist()


def action_shares(actions: np.ndarray, action_count: int) -> list[float]:
    """Return the fraction of steps spent on each action, by action index.

    actions holds integer actions from 0 to action_count - 1. An empty array
    gives all zeros rather than dividing by zero.
    """
    return shares_from_counts(np.bincount(actions, minlength=action_count))


def evaluate_policy(
    model: ActionPolicy, env: CryptoAllocEnv, *, seed: int = 0
) -> PerformanceMetrics:
    """Run one deterministic episode and calculate its shared metrics.

    The metrics are :func:`rollout_metrics` of :func:`rollout_policy`, so
    the policy is scored exactly like the baselines.
    """
    return rollout_metrics(rollout_policy(model, env, seed=seed))


def _info_number(info: dict[str, object], key: str) -> float:
    """Return info[key] as a float, rejecting non-numbers and bools.

    Raises:
        TypeError: If the value is not an int or float (booleans are
            not accepted).
    """
    value = info[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"environment {key} must be numeric")
    return float(value)
