"""The random-policy null: how a coin-flipping policy does on the same days.

A learned policy that churns about as much as a random one, and earns about as
much, has learned nothing a coin flip would not. This runs many policies that
pick one of the four allocations uniformly at random each day through the same
execution engine, fees and slippage as the trained policy and the baselines,
summarises their results and says where the policy falls in that
distribution. It only describes a run and never feeds training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from advisor.baselines import random_policy_draws
from advisor.config import ExperimentConfig
from advisor.env import ACTION_COUNT
from advisor.eval import calculate_metrics
from advisor.eval.stats import cumulative_return
from advisor.training.fold import TrainingData
from advisor.training.summary import PERCENTILES, RandomPolicyNull

# Fixed settings, so every run describes the same null; the draws shape only
# how a run is reported, never its training, so they are not config fields.
NULL_DRAWS = 1000
NULL_SEED = 0


def _percentiles(values: np.ndarray) -> dict[str, float]:
    """Return the PERCENTILES of values keyed p05, p25 and so on (or empty)."""
    if values.size == 0:
        return {}
    points = np.percentile(values, PERCENTILES)
    return {
        f"p{percentile:02d}": float(point)
        for percentile, point in zip(PERCENTILES, points, strict=True)
    }


def _mid_rank(values: np.ndarray, reference: float) -> float:
    """Return the share of values below reference, ties counting half.

    A reference above every value ranks 1.0 and one below every value ranks
    0.0.

    Raises:
        ValueError: If there are no values to compare with.
    """
    if values.size == 0:
        raise ValueError("values must not be empty")
    below = float(np.mean(values < reference))
    tied = float(np.mean(values == reference))
    return below + tied / 2.0


def matched_switch_probability(actions: np.ndarray) -> float:
    """Return the switching probability that matches a policy's trading.

    A random policy that draws a fresh uniform action with probability p
    changes action on a share p * (n - 1) / n of days, where n is the number
    of actions, so p = share * n / (n - 1), capped at 1, reproduces a policy
    whose action changed on that share of days.

    Raises:
        ValueError: If there are fewer than two actions to compare.
    """
    if len(actions) < 2:
        raise ValueError("at least two actions are needed to measure trading")
    changed = float(np.mean(actions[1:] != actions[:-1]))
    return min(1.0, changed * ACTION_COUNT / (ACTION_COUNT - 1))


def random_policy_null(
    config: ExperimentConfig,
    data: TrainingData,
    policy_sharpe: float | None,
    policy_cumulative_return: float,
    *,
    switch_probability: float,
) -> RandomPolicyNull:
    """Run NULL_DRAWS random policies on the validation days; summarise them.

    The days, fee and slippage are those of the policy's validation episode
    (decisions on the validation features' dates). switch_probability is how
    often a random policy draws a new action (1.0 is a fresh draw every day;
    see random_policy_draws). policy_sharpe and policy_cumulative_return
    place the policy in the distribution as a mid rank (the share of random
    policies it beats, ties counting half); the Sharpe rank is None when the
    policy's Sharpe ratio is undefined. Random draws whose returns do not
    vary have no Sharpe ratio and are left out of the Sharpe distribution.
    """
    simulated = random_policy_draws(
        data.validation_market,
        pd.DatetimeIndex(data.validation_features.index),
        draws=NULL_DRAWS,
        seed=NULL_SEED,
        switch_probability=switch_probability,
        fee_rate=config.fee_rate,
        slippage_model=config.slippage_model,
        slippage_bps=config.slippage_bps,
        slippage_window=config.slippage_window,
        fill_delay=config.fill_delay,
    )
    metrics = [
        calculate_metrics(
            simulated.daily_returns[draw],
            simulated.turnover[draw],
            simulated.costs[draw],
            simulated.weights[draw],
        )
        for draw in range(NULL_DRAWS)
    ]
    sharpes = np.array(
        [item.sharpe for item in metrics if item.sharpe is not None]
    )
    cumulative = np.array(
        [cumulative_return(row) for row in simulated.daily_returns]
    )
    return RandomPolicyNull(
        draws=NULL_DRAWS,
        seed=NULL_SEED,
        switch_probability=switch_probability,
        sharpe_percentiles=_percentiles(sharpes),
        cumulative_return_percentiles=_percentiles(cumulative),
        turnover_percentiles=_percentiles(
            np.array([item.turnover for item in metrics])
        ),
        total_costs_percentiles=_percentiles(
            np.array([item.total_costs for item in metrics])
        ),
        policy_sharpe_rank=(
            None
            if policy_sharpe is None or sharpes.size == 0
            else _mid_rank(sharpes, policy_sharpe)
        ),
        policy_cumulative_return_rank=_mid_rank(
            cumulative, policy_cumulative_return
        ),
    )
