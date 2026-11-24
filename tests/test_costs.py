"""The shared cost function and its Corwin-Schultz slippage estimate."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from advisor.costs import compute_costs, corwin_schultz_spread, slippage_rates


def _bars(highs, lows):
    """Return (high, low) float Series built from two plain sequences."""
    return pd.Series(highs, dtype=float), pd.Series(lows, dtype=float)


def test_spread_has_closed_form_when_both_days_share_a_range():
    """Two identical 100-102 days give the hand-derived spread 0.04 / 2.02.

    The first day has no predecessor, so its estimate is undefined (NaN).
    """
    # Both days span 100-102: alpha reduces to ln(1.02), so
    # S = 2 * (1.02 - 1) / (1.02 + 1).
    high, low = _bars([102, 102, 102], [100, 100, 100])

    spread = corwin_schultz_spread(high, low)

    assert np.isnan(spread.iloc[0])
    assert spread.iloc[1:].to_numpy() == pytest.approx(0.04 / 2.02)


def test_negative_spread_estimates_are_set_to_zero():
    """A negative raw Corwin-Schultz estimate is floored at zero spread.

    A negative spread would otherwise turn slippage into a trading rebate.
    """
    # Tiny daily ranges but a large gap between days: raw estimate < 0.
    high, low = _bars([100.1, 110.1], [100.0, 110.0])

    assert corwin_schultz_spread(high, low).iloc[1] == 0.0


def test_spread_at_t_ignores_later_bars():
    """Daily spreads up to day t are unchanged by appending a wild later bar.

    This pins the no-look-ahead property of the estimator.
    """
    high, low = _bars([102, 103, 104, 150], [100, 101, 99, 60])

    full = corwin_schultz_spread(high, low)
    until_t = corwin_schultz_spread(high.iloc[:3], low.iloc[:3])

    pd.testing.assert_series_equal(full.iloc[:3], until_t)


def _scalar_reference(highs, lows, window):
    """Corwin-Schultz (2012) written with plain math, one day at a time.

    The paper's beta, gamma, alpha and spread formulas, kept deliberately
    independent of the vectorised pandas implementation under test.
    """
    k = 3 - 2 * math.sqrt(2)
    daily = []
    for t in range(1, len(highs)):
        beta = (
            math.log(highs[t] / lows[t]) ** 2
            + math.log(highs[t - 1] / lows[t - 1]) ** 2
        )
        gamma = (
            math.log(max(highs[t], highs[t - 1]) / min(lows[t], lows[t - 1]))
            ** 2
        )
        alpha = (math.sqrt(2 * beta) - math.sqrt(beta)) / k - math.sqrt(
            gamma / k
        )
        daily.append(2 * (math.exp(alpha) - 1) / (1 + math.exp(alpha)))
    smoothed = [
        max(0.0, sum(daily[i - window + 1 : i + 1]) / window)
        for i in range(window - 1, len(daily))
    ]
    return smoothed


@pytest.mark.parametrize("window", [1, 5, 30])
def test_vectorised_spread_matches_a_scalar_reference(window):
    """The pandas spread matches the math reference for each window.

    The parameter axis is the smoothing window: 1 (daily), 5 and 30 days.
    """
    high, low = _random_bars(120)

    expected = _scalar_reference(high.tolist(), low.tolist(), window)
    actual = corwin_schultz_spread(high, low, window).dropna().to_numpy()

    assert len(actual) == len(expected)
    assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_spread_rejects_inverted_bars():
    """A bar whose high is below its low is rejected as corrupt data."""
    high, low = _bars([100, 99], [101, 98])

    with pytest.raises(ValueError, match="high >= low"):
        corwin_schultz_spread(high, low)


def test_spread_rejects_non_positive_lows():
    """A zero low is rejected, as the estimator takes log(high / low)."""
    high, low = _bars([102, 102], [100, 0])

    with pytest.raises(ValueError, match="positive"):
        corwin_schultz_spread(high, low)


@pytest.mark.parametrize("window", [0, -1, 2.0, True, "3"])
def test_spread_rejects_invalid_windows(window):
    """Windows that are not positive plain integers are rejected.

    The parameter axis is the bad window: zero, negative, float, bool, str.
    """
    high, low = _bars([102] * 4, [100] * 4)

    with pytest.raises(ValueError, match="window must be a positive integer"):
        corwin_schultz_spread(high, low, window)


def test_missing_bars_give_undefined_not_zero_estimates():
    """A missing bar gives NaN estimates for the days it touches, not zero."""
    # A NaN bar must stay NaN for every window containing it; flooring it to
    # zero would make the slippage look free.
    high, low = _bars([102, 102, np.nan, 102, 102, 102], [100] * 6)

    spread = corwin_schultz_spread(high, low, window=1)

    assert spread.isna().tolist() == [True, False, True, True, False, False]


def _random_bars(days: int = 300):
    """Return seeded random-walk (high, low) bars with 0-3% half ranges."""
    rng = np.random.default_rng(3)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, days))))
    high = close * (1 + rng.uniform(0, 0.03, days))
    low = close * (1 - rng.uniform(0, 0.03, days))
    return high, low


def test_window_averages_before_flooring():
    """The window averages unclipped daily estimates, then floors at zero.

    Flooring each day first would inflate the smoothed spread about 3x, so
    the 30-day mean must sit well below half the daily-floored mean.
    """
    high, low = _bars([102] * 6, [100] * 6)

    spread = corwin_schultz_spread(high, low, window=3)

    assert spread.iloc[:3].isna().all()
    assert spread.iloc[3:].to_numpy() == pytest.approx(0.04 / 2.02)

    high, low = _random_bars()
    daily = corwin_schultz_spread(high, low, window=1)
    smoothed = corwin_schultz_spread(high, low, window=30)
    assert smoothed.mean() < daily.mean() / 2
    assert (smoothed.dropna() >= 0).all()


def test_smoothed_spread_at_t_ignores_later_bars():
    """A 5-day smoothed spread up to day 40 ignores every bar after it.

    This pins no look-ahead for the rolling mean, not just the daily value.
    """
    high, low = _random_bars(60)

    full = corwin_schultz_spread(high, low, window=5)
    until_t = corwin_schultz_spread(high.iloc[:40], low.iloc[:40], window=5)

    pd.testing.assert_series_equal(full.iloc[:40], until_t)


def test_slippage_rates_for_each_model():
    """Each slippage model returns its documented rate; unknown ones raise.

    none is zero, fixed_bps is 5 bp and corwin_schultz is half
    the smoothed spread.
    """
    high, low = _bars([102] * 5, [100] * 5)

    assert (slippage_rates(high, low, "none") == 0).all()
    fixed = slippage_rates(high, low, "fixed_bps", fixed_bps=5)
    assert fixed.to_numpy() == pytest.approx(0.0005)
    smoothed = slippage_rates(high, low, "corwin_schultz", window=2)
    assert smoothed.iloc[2:].to_numpy() == pytest.approx(0.5 * 0.04 / 2.02)
    with pytest.raises(ValueError, match="unsupported slippage model"):
        slippage_rates(high, low, "bogus")


def test_cash_to_full_btc_pays_one_fee_and_btc_slippage():
    """Cash to 100% BTC has turnover 1, a 10 bp fee and BTC-only slippage.

    ETH's spread is ignored because no ETH weight is traded.
    """
    costs = compute_costs(
        [0.0, 0.0], [1.0, 0.0], 0.001, half_spreads=[0.0005, 0.0003]
    )

    assert costs.turnover == pytest.approx(1.0)
    assert costs.fee == pytest.approx(0.001)
    assert costs.slippage == pytest.approx(0.0005)
    assert costs.total == pytest.approx(0.0015)


def test_btc_to_eth_switch_charges_each_asset_its_own_spread():
    """A full BTC to ETH switch has turnover 2 and pays both half-spreads.

    The sale is charged at BTC's spread and the purchase at ETH's.
    """
    costs = compute_costs(
        [1.0, 0.0], [0.0, 1.0], 0.001, half_spreads=[0.0005, 0.0003]
    )

    assert costs.turnover == pytest.approx(2.0)
    assert costs.fee == pytest.approx(0.002)
    assert costs.slippage == pytest.approx(0.0005 + 0.0003)


def test_partial_trade_and_disabled_slippage():
    """Selling 0.25 BTC to buy 0.25 ETH has turnover 0.5 and a fee only.

    Omitting half_spreads means no slippage is charged at all.
    """
    costs = compute_costs([0.5, 0.0], [0.25, 0.25], 0.002)

    assert costs.turnover == pytest.approx(0.5)
    assert costs.fee == pytest.approx(0.001)
    assert costs.slippage == 0.0


def test_no_trade_costs_nothing():
    """Holding the same weights pays no fee or slippage, even with spreads."""
    costs = compute_costs([0.5, 0.5], [0.5, 0.5], 0.001, [0.01, 0.01])

    assert costs.total == 0.0


def test_weights_summing_to_one_up_to_float_noise_are_accepted():
    """Weights overshooting a sum of 1 by 1e-12 are tolerated, not rejected.

    Rebalanced weights carry float noise that must not abort a backtest.
    """
    costs = compute_costs([0.5, 0.5 + 1e-12], [0.0, 0.0], 0.001)

    assert costs.turnover == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("old", "new", "fee", "spreads", "message"),
    [
        ([-0.1, 0.5], [0.5, 0.5], 0.001, None, "non-negative"),
        ([np.nan, 0.5], [0.5, 0.5], 0.001, None, "finite"),
        ([0.5, 0.5], [np.inf, 0.0], 0.001, None, "finite"),
        ([0.6, 0.5], [0.5, 0.5], 0.001, None, "at most 1"),
        ([0.5, 0.5], [0.6, 0.5], 0.001, None, "at most 1"),
        ([0.5], [0.5, 0.5], 0.001, None, "same length"),
        ([[0.5, 0.5]], [[0.5, 0.5]], 0.001, None, "1D"),
        ([0.5, 0.5], [0.5, 0.5], 1.0, None, "fee_rate"),
        ([0.5, 0.5], [0.5, 0.5], -0.001, None, "fee_rate"),
        ([0.5, 0.5], [0.5, 0.5], np.nan, None, "fee_rate"),
        ([0.5, 0.5], [0.5, 0.5], True, None, "fee_rate"),
        ([0.5, 0.5], [0.5, 0.5], 0.001, [-0.1, 0.0], "half_spreads"),
        ([0.5, 0.5], [0.5, 0.5], 0.001, [np.nan, 0.0], "half_spreads"),
        ([0.5, 0.5], [0.5, 0.5], 0.001, [0.0], "half_spreads"),
    ],
)
def test_invalid_inputs_are_rejected(old, new, fee, spreads, message):
    """Malformed weights, fee rates and half-spreads each raise ValueError.

    The parameter axis is the invalid input, paired with the expected error
    text: negative, non-finite, over-allocated, ragged or non-1D weights, then
    out-of-range or boolean fees, then bad half-spreads.
    """
    with pytest.raises(ValueError, match=message):
        compute_costs(old, new, fee, spreads)
