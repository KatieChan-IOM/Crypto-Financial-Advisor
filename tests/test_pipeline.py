"""Real snapshot through config, features, scaler and costs."""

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
    return load_configured_snapshot(CONFIG, ROOT / "data" / "snapshots")


def test_features_start_after_warmup_and_fill_the_training_window(market):
    features = compute_features(market)
    window = CONFIG.window

    assert features.index[0].date() == window.train_start
    assert (features.index[0] - market["timestamp"].min()).days == WARMUP_DAYS
    train = select_dates(features, window.train_start, window.train_end)
    validation = select_dates(
        features, window.validation_start, window.validation_end
    )
    assert len(train) == 578
    assert len(validation) == 92
    assert np.isfinite(train.to_numpy()).all()


def test_fold_scaler_is_fitted_on_training_rows_only(market):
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
        assert usable.max() < 0.05


def test_slippage_window_may_be_as_long_as_the_warmup_but_no_longer(market):
    btc = market[market["symbol"] == "BTC/USDT"].set_index("timestamp")
    first_usable = btc.index.min() + pd.Timedelta(days=WARMUP_DAYS)

    def rate_on_first_usable_day(window):
        rates = slippage_rates(
            btc["high"], btc["low"], "corwin_schultz", window=window
        )
        return rates.loc[first_usable]

    assert np.isfinite(rate_on_first_usable_day(WARMUP_DAYS))
    assert np.isnan(rate_on_first_usable_day(WARMUP_DAYS + 1))


def test_averaging_before_flooring_cuts_slippage_about_threefold(market):
    first_usable = market["timestamp"].min() + pd.Timedelta(days=WARMUP_DAYS)
    for symbol in ("BTC/USDT", "ETH/USDT"):
        coin = market[market["symbol"] == symbol].set_index("timestamp")
        floored_daily = slippage_rates(
            coin["high"], coin["low"], "corwin_schultz", window=1
        ).loc[first_usable:]
        averaged = slippage_rates(
            coin["high"], coin["low"], "corwin_schultz", window=30
        ).loc[first_usable:]

        assert 2.5 < floored_daily.mean() / averaged.mean() < 3.5
        assert 0.0020 < averaged.mean() < 0.0035


def test_a_full_trade_on_the_real_data_costs_what_the_formula_says(market):
    day = pd.Timestamp("2019-05-16", tz="UTC")
    rates = []
    for symbol in ("BTC/USDT", "ETH/USDT"):
        coin = market[market["symbol"] == symbol].set_index("timestamp")
        rates.append(
            slippage_rates(
                coin["high"],
                coin["low"],
                CONFIG.slippage_model,
                window=CONFIG.slippage_window,
            ).loc[day]
        )

    costs = compute_costs(
        [0.0, 0.0], [1.0, 0.0], CONFIG.fee_rate, np.array(rates)
    )

    assert costs.fee == pytest.approx(CONFIG.fee_rate)
    assert costs.slippage == pytest.approx(rates[0])
    assert costs.total > CONFIG.fee_rate
