"""The project's single trading-cost model: fee plus spread slippage.

Conventions (fixed for the prototype):

* Weights are the risky-asset weights [BTC, ETH]; cash is implicit as
  1 - sum(weights). Turnover is sum(|w_new - w_old|) over the risky
  assets only, so moving from cash to 100% BTC has a turnover of 1.0.
* Rates (fee, slippage, spreads) and costs are fractions of price or of
  portfolio value, not percentages; BPS converts basis points.
* Slippage per asset is a half-spread applied to the weight traded in that
  asset. The primary model is fixed_bps, a constant half-spread (3 bp), set
  from trade data (see docs/methods.md and
  reports/slippage_calibration.json). corwin_schultz, half the Corwin-Schultz
  spread estimated from days t-1 and t and averaged over a trailing window,
  is kept as a stress case: on the training days it averaged about 35 bp
  against 2 to 3 bp measured. The decision is made at the close of day t and
  filled at the open of day t+1 (or later with a fill delay), so only data up
  to day t is used.
* For corwin_schultz, daily estimates are averaged *before* negative values
  are floored at zero. Flooring each day first inflates the average about
  threefold on the prototype snapshot (mean slippage of about 81/98 bps
  instead of 26/30 bps for BTC/ETH). A window of 1 reproduces the
  daily-floored estimate (the harshest stress case). Models: none (fee only),
  fixed_bps and corwin_schultz.

Reference: Corwin and Schultz (2012), "A Simple Way to Estimate Bid-Ask
Spreads from Daily High and Low Prices", Journal of Finance 67(2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from advisor.config import SLIPPAGE_MODELS, SlippageModel

# (sqrt(2) - 1)**2. The volatility part of a high-low range grows with
# sqrt(time) but the spread part does not, so sqrt(beta) - sqrt(gamma) equals
# (sqrt(2) - 1) times the spread's contribution; dividing by K below turns
# that difference into alpha (Corwin and Schultz 2012).
_K = 3 - 2 * np.sqrt(2)
# Slack for float noise in weights that should sum to exactly 1.
_WEIGHT_TOLERANCE = 1e-9
BPS = 1e-4


@dataclass(frozen=True)
class TradeCosts:
    """Costs of one rebalance, as fractions of portfolio value at the fill.

    turnover is sum(|w_new - w_old|) over the risky assets (a full
    switch from BTC to ETH is 2.0), fee is turnover * fee_rate and
    slippage is each asset's traded weight times its half-spread.
    """

    turnover: float
    fee: float
    slippage: float

    @property
    def total(self) -> float:
        """Fee plus slippage, as a fraction of portfolio value."""
        return self.fee + self.slippage


def corwin_schultz_spread(
    high: pd.Series, low: pd.Series, window: int = 1
) -> pd.Series:
    """Estimate the Corwin-Schultz (2012) bid-ask spread from daily bars.

    Returns the full relative spread as a fraction of price (not bps and not
    the half-spread; :func:`slippage_rates` halves it). high and low
    are one coin's daily series in date order, without gaps, and share an
    index. With H and L the day's high and low, the estimate at day t
    uses days t-1 and t only:

    * beta = ln(H_t/L_t)**2 + ln(H_{t-1}/L_{t-1})**2, the squared
      one-day ranges.
    * gamma = ln(max(H_t, H_{t-1}) / min(L_t, L_{t-1}))**2, the squared
      two-day range.
    * alpha = (sqrt(2*beta) - sqrt(beta)) / K - sqrt(gamma / K) with
      K = 3 - 2*sqrt(2). This is the spread, in log terms, left once the
      volatility part of the range is removed: volatility scales with the
      square root of time while the spread does not, which is also why
      K = (sqrt(2) - 1)**2.
    * daily spread = 2 * (exp(alpha) - 1) / (1 + exp(alpha)).

    The trailing window mean of the unclipped daily values is then
    floored at zero (daily values are often negative and must be allowed to
    cancel before flooring). The first window values are NaN, as are any
    values whose window contains a NaN bar. window=1 floors each day.

    Raises:
        ValueError: If window is not a positive int, or a bar has
            high < low or a non-positive low.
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
    """Return one asset's per-day slippage rate (half-spread) as a fraction.

    The value at day t is known at day t's close, so it can price the fill of
    a decision taken at that close. none is zero; fixed_bps is the
    constant fixed_bps basis points (zero unless given, so pass it
    explicitly); corwin_schultz is half of
    :func:`corwin_schultz_spread` over window days and is NaN until the
    window has filled. EnvSettings caps the window at the 60-day feature
    warm-up so the rate is defined on every usable day.

    Raises:
        ValueError: If model is not a supported slippage model.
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
    """Return the cost of rebalancing from weights_old to weights_new.

    The one cost function shared by the environment and the baselines (via
    advisor.execution). Both weight vectors are risky-asset weights at
    the fill, long-or-cash (non-negative, summing to at most 1). The fee is
    fee_rate on the turnover and slippage charges each asset's traded
    weight its own half_spreads entry (see :func:`slippage_rates`);
    None disables slippage.

    Raises:
        ValueError: If the weights are not finite, non-negative, equally
            shaped 1D arrays summing to at most 1, if fee_rate is not in
            [0, 1), or if half_spreads does not match the weights'
            shape or is not finite and non-negative.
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
