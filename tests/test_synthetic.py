"""Synthetic diagnostic markets, segments and policy evaluation."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advisor.config import WARMUP_DAYS, load_config
from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv
from advisor.synthetic import (
    evaluate_synthetic_policy,
    make_market,
    make_segment,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "proto.yaml"
BTC, ETH = MARKET_SYMBOLS


def _coin(market: pd.DataFrame, symbol: str) -> pd.DataFrame:
    return market[market["symbol"] == symbol].reset_index(drop=True)


def _lag_one_autocorrelation(market: pd.DataFrame, symbol: str) -> float:
    returns = np.diff(np.log(_coin(market, symbol)["close"].to_numpy()))
    return float(np.corrcoef(returns[:-1], returns[1:])[0, 1])


class _FixedAction:
    """A policy that always picks the same action."""

    num_timesteps = 0

    def __init__(self, action: int) -> None:
        self.action = action

    def predict(self, observation: np.ndarray, *, deterministic: bool = False):
        return np.int64(self.action), None


def test_market_is_deterministic_per_seed_and_valid() -> None:
    market = make_market(90, seed=3, signal=0.3)

    validate_ohlcv(market)
    pd.testing.assert_frame_equal(market, make_market(90, 3, 0.3))
    assert not market.equals(make_market(90, 4, 0.3))
    assert len(market) == 2 * 90
    assert market["timestamp"].min() == pd.Timestamp("2017-08-17", tz="UTC")


def test_each_open_is_the_previous_close() -> None:
    for symbol in MARKET_SYMBOLS:
        coin = _coin(make_market(50, seed=1, signal=0.3), symbol)

        assert (
            coin["open"].iloc[1:].tolist() == coin["close"].iloc[:-1].tolist()
        )


def test_the_signal_is_planted_in_btc_returns_only() -> None:
    days = 3000
    planted = make_market(days, seed=0, signal=0.3)
    noise = make_market(days, seed=0, signal=0.0)

    # The standard error of each estimate is about 0.02.
    assert 0.2 < _lag_one_autocorrelation(planted, BTC) < 0.4
    assert abs(_lag_one_autocorrelation(planted, ETH)) < 0.1
    assert abs(_lag_one_autocorrelation(noise, BTC)) < 0.1
    assert abs(_lag_one_autocorrelation(noise, ETH)) < 0.1


def test_signal_is_the_only_difference_between_planted_and_noise() -> None:
    planted = make_market(200, seed=5, signal=0.3)
    noise = make_market(200, seed=5, signal=0.0)

    pd.testing.assert_frame_equal(_coin(planted, ETH), _coin(noise, ETH))
    assert not _coin(planted, BTC)["close"].equals(_coin(noise, BTC)["close"])


def test_segment_without_a_scaler_is_fitted_on_its_own_rows() -> None:
    days = 120
    market, features, scaled, scaler = make_segment(days, 1, 0.3)

    assert len(market) == 2 * (days + WARMUP_DAYS)
    # The warm-up bars are kept in the market but dropped from the features.
    btc_dates = pd.DatetimeIndex(_coin(market, BTC)["timestamp"])
    assert features.index.equals(btc_dates[WARMUP_DAYS:])
    assert scaled.index.equals(features.index)
    np.testing.assert_allclose(scaled.mean(), 0.0, atol=1e-9)
    np.testing.assert_allclose(scaled.std(ddof=0), 1.0)
    np.testing.assert_allclose(scaler.mean_, features.mean())


def test_a_supplied_scaler_is_applied_unchanged() -> None:
    _, _, _, scaler = make_segment(120, 1, 0.3)
    mean, std = scaler.mean_.copy(), scaler.std_.copy()

    _, features, scaled, returned = make_segment(120, 2, 0.3, scaler)

    assert returned is scaler
    np.testing.assert_array_equal(scaler.mean_, mean)
    np.testing.assert_array_equal(scaler.std_, std)
    np.testing.assert_allclose(
        scaled.to_numpy(), (features.to_numpy() - mean) / std
    )
    # Scaled with the training statistics, the new segment is not centred.
    assert np.abs(scaled.mean()).max() > 0.1


def _segment_and_config(days: int = 80):
    config = replace(load_config(CONFIG_PATH), slippage_model="none")
    market, _, scaled, _ = make_segment(days, 7, 0.3)
    return config, market, scaled


def test_evaluation_covers_the_whole_segment_with_config_costs() -> None:
    config, market, scaled = _segment_and_config()

    result = evaluate_synthetic_policy(_FixedAction(1), config, scaled, market)

    assert set(result) == {
        "annualized_return",
        "sharpe",
        "max_drawdown",
        "turnover",
        "total_costs",
    }
    # Buy BTC on the first day, pay the fee once, then hold to the last day.
    close = _coin(market, BTC).set_index("timestamp")["close"]
    growth = close[scaled.index[-1]] / close[scaled.index[0]] * (1 - 0.001)
    steps = len(scaled) - 1
    assert result["annualized_return"] == pytest.approx(
        math.expm1(math.log(growth) * 365 / steps)
    )
    assert result["turnover"] == pytest.approx(1.0)
    assert result["total_costs"] == pytest.approx(0.001)
    assert result["sharpe"] is not None
    assert -1.0 < result["max_drawdown"] <= 0.0


def test_an_all_cash_policy_has_no_return_risk_or_costs() -> None:
    config, market, scaled = _segment_and_config()

    result = evaluate_synthetic_policy(_FixedAction(0), config, scaled, market)

    assert result == {
        "annualized_return": 0.0,
        "sharpe": None,
        "max_drawdown": 0.0,
        "turnover": 0.0,
        "total_costs": 0.0,
    }
