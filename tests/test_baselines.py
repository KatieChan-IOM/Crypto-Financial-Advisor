import numpy as np
import pandas as pd
import pytest

from advisor.baselines import buy_and_hold_btc, monthly_equal_weight
from advisor.data.validation import MARKET_SYMBOLS


def _market(dates: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for symbol, initial_price, daily_change in (
        (MARKET_SYMBOLS[0], 100.0, 0.01),
        (MARKET_SYMBOLS[1], 50.0, 0.0),
    ):
        for index, timestamp in enumerate(dates):
            close = initial_price * (1 + daily_change) ** index
            rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "open": close,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": 1000.0,
                }
            )
    return pd.DataFrame(rows)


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
