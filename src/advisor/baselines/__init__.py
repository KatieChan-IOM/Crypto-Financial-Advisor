"""Non-learning reference strategies: holds, monthly 50/50 and random."""

from advisor.baselines.strategies import (
    ExecutionSettings,
    RandomPolicyDraws,
    buy_and_hold_btc,
    buy_and_hold_eth,
    hold_cash,
    monthly_equal_weight,
    monthly_static_mix,
    random_policy_draws,
    scheduled_allocation,
)

__all__ = [
    "ExecutionSettings",
    "RandomPolicyDraws",
    "buy_and_hold_btc",
    "buy_and_hold_eth",
    "hold_cash",
    "monthly_equal_weight",
    "monthly_static_mix",
    "random_policy_draws",
    "scheduled_allocation",
]
