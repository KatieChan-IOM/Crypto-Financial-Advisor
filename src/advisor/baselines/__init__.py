"""Non-learning portfolio baselines: buy-and-hold BTC, monthly 50/50."""

from advisor.baselines.strategies import buy_and_hold_btc, monthly_equal_weight

__all__ = ["buy_and_hold_btc", "monthly_equal_weight"]
