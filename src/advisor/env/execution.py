"""Shared portfolio drift, fill, cost and return calculation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from advisor.costs import TradeCosts, compute_costs


@dataclass(frozen=True)
class ExecutionResult:
    portfolio_return: float
    weights_at_fill: np.ndarray
    weights_at_close: np.ndarray
    costs: TradeCosts


def execute_trade_step(
    weights_at_close: np.ndarray,
    target_weights: np.ndarray | None,
    close_prices: np.ndarray,
    next_open_prices: np.ndarray,
    next_close_prices: np.ndarray,
    fee_rate: float,
    half_spreads: np.ndarray | None = None,
) -> ExecutionResult:
    """Execute a close-time target at the next open and mark to next close.

    ``target_weights=None`` holds the portfolio through the fill, allowing
    strategies to avoid rebalancing while still accounting for overnight drift.
    """
    old_weights = np.asarray(weights_at_close, dtype=float)
    closes = np.asarray(close_prices, dtype=float)
    opens = np.asarray(next_open_prices, dtype=float)
    next_closes = np.asarray(next_close_prices, dtype=float)
    if (
        old_weights.ndim != 1
        or closes.shape != old_weights.shape
        or opens.shape != old_weights.shape
        or next_closes.shape != old_weights.shape
    ):
        raise ValueError("weights and price arrays must have matching shapes")
    if (
        not np.isfinite(old_weights).all()
        or (old_weights < 0).any()
        or old_weights.sum() > 1 + 1e-9
    ):
        raise ValueError(
            "weights must be finite, non-negative and sum to at most 1"
        )
    for prices in (closes, opens, next_closes):
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("prices must be finite and positive")

    overnight_asset_factors = opens / closes
    overnight_factor = 1.0 + float(
        old_weights @ (overnight_asset_factors - 1.0)
    )
    weights_at_fill = old_weights * overnight_asset_factors / overnight_factor
    desired_weights = (
        weights_at_fill.copy()
        if target_weights is None
        else np.asarray(target_weights, dtype=float)
    )
    costs = compute_costs(
        weights_at_fill, desired_weights, fee_rate, half_spreads
    )
    if costs.total >= 1:
        raise ValueError("trade costs must be less than portfolio value")

    intraday_asset_factors = next_closes / opens
    intraday_factor = 1.0 + float(
        desired_weights @ (intraday_asset_factors - 1.0)
    )
    portfolio_factor = overnight_factor * (1.0 - costs.total) * intraday_factor
    weights_at_close = (
        desired_weights * intraday_asset_factors / intraday_factor
    )
    return ExecutionResult(
        portfolio_return=portfolio_factor - 1.0,
        weights_at_fill=weights_at_fill.copy(),
        weights_at_close=weights_at_close,
        costs=costs,
    )
