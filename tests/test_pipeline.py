"""End-to-end checks on the real frozen snapshot of the proto config.

The hash-verified snapshot (2017-08-17 to 2019-08-16) is run through the
configured features, scaler and cost model. The test block from 2019-08-17
stays sealed: nothing here reads past the end of validation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advisor.config import WARMUP_DAYS, load_config
from advisor.costs import compute_costs, slippage_rates
from advisor.data import load_configured_snapshot, select_dates
from advisor.features import FoldScaler, compute_features
from advisor.features.engineering import feature_columns

ROOT = Path(__file__).parents[1]
CONFIG = load_config(ROOT / "configs" / "proto.yaml")


@pytest.fixture(scope="module")
def market() -> pd.DataFrame:
    """Load the committed snapshot named by the config, hash-verified.

    Module scope loads it once for all tests; they only read from it.
    """
    return load_configured_snapshot(CONFIG, ROOT / "data" / "snapshots")


def test_features_start_after_warmup_and_fill_the_training_window(market):
    """Features begin one warm-up after the data and are finite in training.

    The first feature day is the configured training start, so no training
    row is built from a partly empty rolling window.
    """
    features = compute_features(market)
    window = CONFIG.window

    assert features.index[0].date() == window.train_start
    assert (features.index[0] - market["timestamp"].min()).days == WARMUP_DAYS
    train = select_dates(features, window.train_start, window.train_end)
    validation = select_dates(
        features, window.validation_start, window.validation_end
    )
    # Window ends are exclusive: 2017-10-16 to 2019-05-16 is 578 days and
    # 2019-05-17 to 2019-08-16 is 92, the last day of the snapshot.
    assert len(train) == 578
    assert len(validation) == 92
    assert np.isfinite(train.to_numpy()).all()


def test_fold_scaler_is_fitted_on_training_rows_only(market):
    """The scaler's mean is the training mean, so training scales to zero.

    Validation is transformed with training statistics, and fitting on
    validation rows would leak the future into the scaling.
    """
    features = compute_features(market)
    window = CONFIG.window
    train = select_dates(features, window.train_start, window.train_end)
    validation = select_dates(
        features, window.validation_start, window.validation_end
    )

    scaler = FoldScaler().fit(train)

    np.testing.assert_allclose(scaler.mean_, train.mean().to_numpy())
    assert scaler.columns_ == feature_columns()
    np.testing.assert_allclose(
        scaler.transform(train).mean(axis=0), 0, atol=1e-9
    )
    assert np.isfinite(scaler.transform(validation)).all()


@pytest.mark.parametrize("model", ["none", "fixed_bps", "corwin_schultz"])
def test_slippage_rates_are_defined_for_every_usable_day(market, model):
    """Every slippage model gives finite, non-negative, small rates daily.

    The parameter axis is the slippage model. Usable days start after the
    warm-up, so a gap or negative rate would corrupt a fill's cost.
    """
    first_usable = market["timestamp"].min() + pd.Timedelta(days=WARMUP_DAYS)
    for symbol in ("BTC/USDT", "ETH/USDT"):
        coin = market[market["symbol"] == symbol].set_index("timestamp")
        rates = slippage_rates(
            coin["high"],
            coin["low"],
            model,
            fixed_bps=CONFIG.slippage_bps,
            window=CONFIG.slippage_window,
        )
        usable = rates.loc[first_usable:]
        assert usable.notna().all()
        assert (usable >= 0).all()
        # Costs stay a small fraction of a trade, never a data artefact.
        # The 5% cap is a generous sanity bound, far above real rates.
        assert usable.max() < 0.05


def test_slippage_window_may_be_as_long_as_the_warmup_but_no_longer(market):
    """A Corwin-Schultz window of the warm-up length works; one more fails.

    The rate on the first usable day is finite for 60 days and undefined
    for 61, so the warm-up always supplies enough leading data.
    """
    btc = market[market["symbol"] == "BTC/USDT"].set_index("timestamp")
    first_usable = btc.index.min() + pd.Timedelta(days=WARMUP_DAYS)

    def rate_on_first_usable_day(window):
        """Return the BTC Corwin-Schultz rate for window on day one."""
        rates = slippage_rates(
            btc["high"], btc["low"], "corwin_schultz", window=window
        )
        return rates.loc[first_usable]

    assert np.isfinite(rate_on_first_usable_day(WARMUP_DAYS))
    assert np.isnan(rate_on_first_usable_day(WARMUP_DAYS + 1))


def test_averaging_before_flooring_cuts_slippage_about_threefold(market):
    """Averaging unclipped estimates first gives about a third of flooring.

    A window of 1 floors every day at 0 and keeps only the positive noise,
    while 30 days average the noise out first. The gap is why the window
    matters to the cost of every trade.
    """
    first_usable = market["timestamp"].min() + pd.Timedelta(days=WARMUP_DAYS)
    for symbol in ("BTC/USDT", "ETH/USDT"):
        coin = market[market["symbol"] == symbol].set_index("timestamp")
        floored_daily = slippage_rates(
            coin["high"], coin["low"], "corwin_schultz", window=1
        ).loc[first_usable:]
        averaged = slippage_rates(
            coin["high"], coin["low"], "corwin_schultz", window=30
        ).loc[first_usable:]

        # The bands are loose guards around the observed ratio of about 3
        # and an averaged mean of 20 to 35 bps, not derived values.
        assert 2.5 < floored_daily.mean() / averaged.mean() < 3.5
        assert 0.0020 < averaged.mean() < 0.0035


def test_a_full_trade_on_the_real_data_costs_what_the_formula_says(market):
    """Going from cash to all BTC costs one fee plus BTC's slippage rate.

    Worked by hand on a real day with the Corwin-Schultz model: turnover is
    1.0, so the fee is the fee rate and the slippage is the BTC rate alone;
    ETH's rate is not charged.
    """
    day = pd.Timestamp("2019-05-16", tz="UTC")
    rates = []
    for symbol in ("BTC/USDT", "ETH/USDT"):
        coin = market[market["symbol"] == symbol].set_index("timestamp")
        rates.append(
            slippage_rates(
                coin["high"],
                coin["low"],
                "corwin_schultz",
                window=CONFIG.slippage_window,
            ).loc[day]
        )

    costs = compute_costs(
        [0.0, 0.0], [1.0, 0.0], CONFIG.fee_rate, np.array(rates)
    )

    assert costs.fee == pytest.approx(CONFIG.fee_rate)
    assert costs.slippage == pytest.approx(rates[0])
    assert costs.total > CONFIG.fee_rate
