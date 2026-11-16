import numpy as np
import pandas as pd
import pytest

from advisor.baselines import buy_and_hold_btc, monthly_equal_weight
from advisor.data.validation import MARKET_SYMBOLS
from tests.helpers import market_frame, ohlc


def _market(dates: pd.DatetimeIndex) -> pd.DataFrame:
    steps = np.arange(len(dates))
    btc_close = 100.0 * (1 + 0.01) ** steps
    eth_close = np.full(len(dates), 50.0)
    return market_frame(
        dates,
        ohlc(btc_close, btc_close),
        ohlc(eth_close, eth_close),
        volume=1000.0,
    )


def test_buy_and_hold_has_one_entry_cost_and_matches_price_ratio() -> None:
    dates = pd.date_range("2020-01-30", periods=35, freq="D", tz="UTC")
    market = _market(dates)

    results = buy_and_hold_btc(market, dates, fee_rate=0.001)
    equity = float(np.prod(1 + results["portfolio_return"].to_numpy()))
    first_fill_price = market.loc[
        (market["timestamp"] == dates[1])
        & (market["symbol"] == MARKET_SYMBOLS[0]),
        "open",
    ].item()
    final_close = market.loc[
        (market["timestamp"] == dates[-1])
        & (market["symbol"] == MARKET_SYMBOLS[0]),
        "close",
    ].item()

    assert equity == pytest.approx(final_close / first_fill_price * 0.999)
    assert results["turnover"].iloc[0] == pytest.approx(1.0)
    assert results["turnover"].iloc[1:].to_numpy() == pytest.approx(
        np.zeros(len(results) - 1), abs=1e-12
    )


def test_buy_and_hold_uses_the_configured_shared_slippage_model() -> None:
    dates = pd.date_range("2020-01-30", periods=5, freq="D", tz="UTC")
    results = buy_and_hold_btc(
        _market(dates),
        dates,
        fee_rate=0.001,
        slippage_model="fixed_bps",
        slippage_bps=5.0,
    )

    assert results["fee"].iloc[0] == pytest.approx(0.001)
    assert results["slippage"].iloc[0] == pytest.approx(0.0005)
    assert results["total_costs"].iloc[0] == pytest.approx(0.0015)
    assert results["total_costs"].iloc[1:].to_numpy() == pytest.approx(
        np.zeros(len(results) - 1), abs=1e-12
    )


def test_equal_weight_rebalances_only_on_month_changes() -> None:
    dates = pd.date_range("2020-01-30", periods=35, freq="D", tz="UTC")
    results = monthly_equal_weight(_market(dates), dates)
    expected_rebalance_dates = [
        dates[index + 1]
        for index in range(len(dates) - 1)
        if index == 0 or dates[index + 1].month != dates[index].month
    ]

    assert results.index[results["turnover"] > 1e-12].tolist() == (
        expected_rebalance_dates
    )
    assert results.loc[expected_rebalance_dates, "btc_weight"].to_numpy() == (
        pytest.approx(np.full(len(expected_rebalance_dates), 0.5))
    )
