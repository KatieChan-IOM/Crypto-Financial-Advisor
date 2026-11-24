"""Performance metrics for daily, after-cost portfolio results.

Conventions: a 365-day year (crypto trades every day), a zero risk-free rate
and zero minimum acceptable return, and daily returns that are already net of
fees and slippage. Returns, drawdowns and costs are fractions, not percent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PerformanceMetrics:
    """Summary of one daily result series (see :func:`calculate_metrics`).

    ``annualized_return`` is the geometric annualised return and
    ``max_drawdown`` the worst peak-to-trough fall, a non-positive fraction.
    ``sharpe`` and ``sortino`` are annualised and ``None`` when undefined.
    ``turnover`` and ``total_costs`` are *sums* over the period (not daily
    averages or annualised): total traded weight and total fee plus slippage
    as fractions of portfolio value. ``time_in_market`` is the fraction of
    days that end with any risky exposure.
    """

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

    Inputs are per-day arrays of one length ``n`` (dates in order):
    ``daily_returns`` are simple net returns (each above -1), ``turnover``
    and ``costs`` are the day's traded weight and fee plus slippage (both
    non-negative), and ``risky_weights`` has shape ``(n, assets)`` with the
    long-or-cash weights at each day's close.

    * ``annualized_return`` is geometric: ``exp(mean log return * periods)
      - 1``.
    * Sharpe is ``mean / std * sqrt(periods)`` with the sample standard
      deviation (ddof 1) and a zero risk-free rate.
    * Sortino replaces the deviation with the zero-MAR downside RMS,
      ``sqrt(mean(min(r, 0)**2))``, taken over *all* days (positive days
      count as zero, not dropped).
    * ``max_drawdown`` is measured on the cumulative equity curve that starts
      at 1.0, so a loss on the very first day already counts.

    Undefined ratios (no variance, or no downside) are returned as ``None``.

    Raises:
        ValueError: If the arrays are empty, misaligned, not finite or out of
            bounds, or ``periods_per_year`` is not a positive ``int``.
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
    # Identical returns can leave a float-noise deviation (0.1 three times
    # has a mean 1 ulp off), which would give a Sharpe of about 1e17 instead
    # of "undefined". Treat a deviation within a few ulps of the returns'
    # scale as zero, as FoldScaler does for constant columns.
    noise = 8 * np.finfo(float).eps * float(np.max(np.abs(returns)))
    sharpe = (
        float(np.mean(returns) / volatility * math.sqrt(periods_per_year))
        if volatility > noise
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
    # Seed the running peak with the starting capital of 1.0, then drop it.
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    max_drawdown = float(np.min(equity / running_peak - 1.0))
    return PerformanceMetrics(
        annualized_return=annualized_return,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_drawdown,
        turnover=float(daily_turnover.sum()),
        total_costs=float(daily_costs.sum()),
        # The threshold ignores float residue in weights that are really zero.
        time_in_market=float(np.mean(weights.sum(axis=1) > 1e-12)),
    )
