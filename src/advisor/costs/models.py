"""The project's single trading-cost model: fee plus spread slippage.

Conventions (fixed for the prototype):

* Weights are the risky-asset weights ``[BTC, ETH]``; cash is implicit as
  ``1 - sum(weights)``. Turnover is ``sum(|w_new - w_old|)`` over the risky
  assets only, so moving from cash to 100% BTC has a turnover of 1.0.
* Slippage per asset is half the Corwin-Schultz spread, estimated from days
  t-1 and t and averaged over a trailing window, applied to the weight traded
  in that asset. The decision is made at the close of day t and filled at the
  open of day t+1, so only data up to day t is used.
* Daily estimates are averaged *before* negative values are floored at zero.
  Flooring each day first inflates the average about threefold on this data.
  A window of 1 reproduces the daily-floored estimate (stress case). Models:
  ``none``, ``fixed_bps`` (constant half-spread) and ``corwin_schultz``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from advisor.config import SLIPPAGE_MODELS, SlippageModel

_K = 3 - 2 * np.sqrt(2)
_WEIGHT_TOLERANCE = 1e-9
BPS = 1e-4


@dataclass(frozen=True)
class TradeCosts:
    """Costs as fractions of portfolio value."""

    turnover: float
    fee: float
    slippage: float

    @property
    def total(self) -> float:
        return self.fee + self.slippage


def corwin_schultz_spread(
    high: pd.Series, low: pd.Series, window: int = 1
) -> pd.Series:
    """Corwin-Schultz (2012) high-low spread estimate, as a fraction of price.

    The daily value at day t uses the bars of days t-1 and t. The trailing
    ``window`` mean of the unclipped daily values is then floored at zero, so
    the first ``window`` values are NaN. ``window=1`` floors each day.
    """
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    if (high < low).any() or (low <= 0).any():
        raise ValueError("high and low must be positive with high >= low")
    log_range = (high / low).transform(np.log)
    beta = log_range**2 + log_range.shift(1) ** 2
    two_day_range = np.log(high.rolling(2).max() / low.rolling(2).min())
    gamma = two_day_range**2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    daily = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return daily.rolling(window).mean().clip(lower=0.0)


def slippage_rates(
    high: pd.Series,
    low: pd.Series,
    model: SlippageModel,
    *,
    fixed_bps: float = 0.0,
    window: int = 30,
) -> pd.Series:
    """One asset's per-day slippage rate (half-spread) for the chosen model.

    The value at day t is known at day t's close. ``corwin_schultz`` is NaN
    until its window has filled, which the 60-day feature warm-up covers.
    """
    if model not in SLIPPAGE_MODELS:
        raise ValueError(f"unsupported slippage model: {model}")
    if model == "none":
        return pd.Series(0.0, index=high.index)
    if model == "fixed_bps":
        return pd.Series(fixed_bps * BPS, index=high.index)
    return 0.5 * corwin_schultz_spread(high, low, window)


def compute_costs(
    weights_old: np.ndarray,
    weights_new: np.ndarray,
    fee_rate: float,
    half_spreads: np.ndarray | None = None,
) -> TradeCosts:
    """Cost of rebalancing from ``weights_old`` to ``weights_new``.

    ``half_spreads`` holds each risky asset's slippage rate for the day (see
    :func:`slippage_rates`); ``None`` disables slippage.
    """
    old = np.asarray(weights_old, dtype=float)
    new = np.asarray(weights_new, dtype=float)
    if old.ndim != 1 or old.shape != new.shape:
        raise ValueError("weights must be 1D arrays of the same length")
    for weights in (old, new):
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("weights must be finite and non-negative")
        if weights.sum() > 1 + _WEIGHT_TOLERANCE:
            raise ValueError("weights must sum to at most 1")
    if isinstance(fee_rate, bool) or not 0 <= fee_rate < 1:
        raise ValueError("fee_rate must be in [0, 1)")

    traded = np.abs(new - old)
    if half_spreads is None:
        slippage = 0.0
    else:
        spreads = np.asarray(half_spreads, dtype=float)
        if spreads.shape != old.shape:
            raise ValueError("half_spreads must match the weights' shape")
        if not np.isfinite(spreads).all() or (spreads < 0).any():
            raise ValueError("half_spreads must be finite and non-negative")
        slippage = float(traded @ spreads)
    return TradeCosts(
        turnover=float(traded.sum()),
        fee=float(traded.sum() * fee_rate),
        slippage=slippage,
    )
