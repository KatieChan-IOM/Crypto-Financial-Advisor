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
    """Summary of one daily result series (see calculate_metrics).

    Attributes:
        annualized_return: Geometric annualised return.
        sharpe, sortino: Annualised; None when undefined.
        max_drawdown: Worst peak-to-trough fall (zero or negative).
        turnover: Total traded weight over the period (a sum).
        total_costs: Total fee plus slippage over the period (a sum).
        time_in_market: Share of days ending with any risky exposure.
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

    * annualized_return: exp(mean log return * periods) - 1.
    * sharpe: mean / std * sqrt(periods), sample std (ddof 1), zero
      risk-free rate.
    * sortino: as Sharpe with the zero-MAR downside RMS
      sqrt(mean(min(r, 0)**2)) over all days (positive days count as 0).
    * max_drawdown: on the equity curve starting at 1.0, so a first-day
      loss counts.

    Undefined ratios (no variance, or no downside) are None.

    Args:
        daily_returns: Net simple returns, each above -1, in date order.
        turnover: Each day's traded weight (non-negative).
        costs: Each day's fee plus slippage (non-negative).
        risky_weights: Shape (days, assets), long-or-cash weights at each
            close.
        periods_per_year: Annualisation factor.

    Raises:
        ValueError: If the arrays are empty, misaligned, not finite or out
            of bounds, or periods_per_year is not a positive int.
    """
    returns, daily_turnover, daily_costs, weights = _validated_inputs(
        daily_returns, turnover, costs, risky_weights
    )
    if type(periods_per_year) is not int or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")

    annual_log_return = (
        np.log1p(returns).sum() * periods_per_year / returns.size
    )
    return PerformanceMetrics(
        annualized_return=math.expm1(float(annual_log_return)),
        sharpe=_sharpe(returns, periods_per_year),
        sortino=_sortino(returns, periods_per_year),
        max_drawdown=_max_drawdown(returns),
        turnover=float(daily_turnover.sum()),
        total_costs=float(daily_costs.sum()),
        # The threshold ignores float residue in weights that are really zero.
        time_in_market=float(np.mean(weights.sum(axis=1) > 1e-12)),
    )


def _validated_inputs(
    daily_returns: np.ndarray,
    turnover: np.ndarray,
    costs: np.ndarray,
    risky_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the inputs as float arrays after checking shapes and bounds."""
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
    return returns, daily_turnover, daily_costs, weights


def _sharpe(returns: np.ndarray, periods_per_year: int) -> float | None:
    """Annualised Sharpe ratio (ddof 1, zero risk-free), None if undefined."""
    volatility = float(np.std(returns, ddof=1)) if returns.size > 1 else 0.0
    # Identical returns can leave a float-noise deviation (0.1 three times
    # has a mean 1 ulp off), which would give a Sharpe of about 1e17 instead
    # of "undefined". Treat a deviation within a few ulps of the returns'
    # scale as zero, as FoldScaler does for constant columns.
    noise = 8 * np.finfo(float).eps * float(np.max(np.abs(returns)))
    if volatility <= noise:
        return None
    return float(np.mean(returns) / volatility * math.sqrt(periods_per_year))


def _sortino(returns: np.ndarray, periods_per_year: int) -> float | None:
    """Annualised Sortino ratio (zero-MAR downside RMS), None if undefined."""
    downside_deviation = float(np.sqrt(np.mean(np.minimum(returns, 0) ** 2)))
    if downside_deviation == 0:
        return None
    return float(
        np.mean(returns) / downside_deviation * math.sqrt(periods_per_year)
    )


def _max_drawdown(returns: np.ndarray) -> float:
    """Deepest fall of the equity curve below its peak, starting from 1.0."""
    equity = np.cumprod(1.0 + returns)
    # Seed the running peak with the starting capital of 1.0, then drop it.
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    return float(np.min(equity / running_peak - 1.0))
