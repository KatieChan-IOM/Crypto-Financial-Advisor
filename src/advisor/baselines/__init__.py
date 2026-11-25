"""Non-learning reference strategies: holds, monthly 50/50 and random."""

from advisor.baselines.strategies import (
    RandomPolicyDraws,
    buy_and_hold_btc,
    buy_and_hold_eth,
    hold_cash,
    monthly_equal_weight,
    random_policy_draws,
)

__all__ = [
    "RandomPolicyDraws",
    "buy_and_hold_btc",
    "buy_and_hold_eth",
    "hold_cash",
    "monthly_equal_weight",
    "random_policy_draws",
]
