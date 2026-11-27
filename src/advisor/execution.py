"""Shared portfolio drift, fill, cost and return calculation.

The environment, the baselines and the diagnostics all call
execute_trade_step, so every strategy pays the same costs and sees the
same overnight and intraday drift. Weights are risky weights [BTC, ETH] as
fractions of portfolio value; cash is implicit as 1 - sum(weights).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from advisor.costs import TradeCosts, compute_costs

# Target [BTC, ETH] weights of each discrete action: cash, all BTC, all ETH,
# half and half. Weights are never negative and sum to at most 1, so the
# portfolio is never short or leveraged; cash is whatever is left over. Shared
# by the environment and the random-policy baseline so both mean the same by
# an action.
ACTION_WEIGHTS = np.array(
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
    dtype=float,
)


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of one decision, from close t to close t+1.

    Attributes:
        portfolio_return: Net return over the step, after fee and slippage.
        weights_at_fill: Risky weights just before the fill, after drifting
            from close t to open t+1.
        weights_at_close: Risky weights at close t+1; carried into the next
            step.
        costs: Turnover, fee and slippage as fractions of portfolio value.
    """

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
    """Fill a close-time target at the next open and mark to the next close.

    The portfolio drifts from close t to open t+1, trades to the target at
    that open (paying costs), then drifts to close t+1.

    Args:
        weights_at_close: Risky weights held at close t.
        target_weights: Target risky weights; None holds through the fill
            (still drifting overnight).
        half_spreads: Per-asset slippage rates known at close t; None means
            no slippage.

    Raises:
        ValueError: For mismatched shapes, invalid weights or prices, or
            costs that would consume the whole portfolio.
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
    # The tolerance absorbs rounding in weights that earlier steps produced.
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

    # A weight is a share of current portfolio value and cash does not move,
    # so the portfolio grows by w·(growth - 1). Dividing each risky weight by
    # that factor renormalises the shares to the new value.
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
    # The target weights are validated here, together with the fee rate and
    # the slippage rates.
    costs = compute_costs(
        weights_at_fill, desired_weights, fee_rate, half_spreads
    )
    # Turnover can reach 2 (a full switch), so a fee rate below 1 does not
    # by itself keep the costs below the portfolio's value.
    if costs.total >= 1:
        raise ValueError("trade costs must be less than portfolio value")

    # Costs are a proportional haircut on the whole portfolio at the fill,
    # so the target weights hold afterwards and then drift to the close.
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
