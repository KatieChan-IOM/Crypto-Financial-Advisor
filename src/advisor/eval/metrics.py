"""Performance metrics for daily, after-cost portfolio results."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PerformanceMetrics:
    annualized_return: float
    sharpe: float | None
    sortino: float | None
    max_drawdown: float
    turnover: float
    total_costs: float
    time_in_market: float


def calculate_metrics(
    daily_returns: np.ndarray,
    turnover: np.ndarray,
    costs: np.ndarray,
    risky_weights: np.ndarray,
    *,
    periods_per_year: int = 365,
) -> PerformanceMetrics:
    """Calculate annualised performance, risk, trading and exposure metrics.

    Sharpe uses sample standard deviation; Sortino uses the zero-return
    downside RMS over all periods. Undefined ratios are returned as ``None``.
    """
    returns = np.asarray(daily_returns, dtype=float)
    daily_turnover = np.asarray(turnover, dtype=float)
    daily_costs = np.asarray(costs, dtype=float)
    weights = np.asarray(risky_weights, dtype=float)
    if returns.ndim != 1 or returns.size == 0:
        raise ValueError("daily_returns must be a non-empty 1D array")
    if (
        daily_turnover.shape != returns.shape
        or daily_costs.shape != returns.shape
        or weights.ndim != 2
        or weights.shape[0] != returns.size
    ):
        raise ValueError("metric inputs must contain the same number of days")
    if (
        not np.isfinite(returns).all()
        or (returns <= -1).any()
        or not np.isfinite(daily_turnover).all()
        or (daily_turnover < 0).any()
        or not np.isfinite(daily_costs).all()
        or (daily_costs < 0).any()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or (weights.sum(axis=1) > 1 + 1e-9).any()
    ):
        raise ValueError(
            "metric inputs must be finite and within valid bounds"
        )
    if type(periods_per_year) is not int or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")

    annual_log_return = (
        np.log1p(returns).sum() * periods_per_year / returns.size
    )
    annualized_return = math.expm1(float(annual_log_return))
    volatility = float(np.std(returns, ddof=1)) if returns.size > 1 else 0.0
    sharpe = (
        float(np.mean(returns) / volatility * math.sqrt(periods_per_year))
        if volatility > 0
        else None
    )
    downside_deviation = float(np.sqrt(np.mean(np.minimum(returns, 0) ** 2)))
    sortino = (
        float(
            np.mean(returns) / downside_deviation * math.sqrt(periods_per_year)
        )
        if downside_deviation > 0
        else None
    )

    equity = np.cumprod(1.0 + returns)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    max_drawdown = float(np.min(equity / running_peak - 1.0))
    return PerformanceMetrics(
        annualized_return=annualized_return,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_drawdown,
        turnover=float(daily_turnover.sum()),
        total_costs=float(daily_costs.sum()),
        time_in_market=float(np.mean(weights.sum(axis=1) > 1e-12)),
    )
