"""Baselines through the shared execution engine and cost model."""

import numpy as np
import pandas as pd
import pytest

from advisor.baselines import buy_and_hold_btc, monthly_equal_weight
from advisor.costs import slippage_rates
from advisor.data.validation import MARKET_SYMBOLS
from tests.helpers import daily_index, market_frame, ohlc, random_market


def _market(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Build a market where BTC grows 1% a day and ETH is flat at 50.

    Each bar opens at its own close, so there is no intraday move and the
    whole daily change happens overnight. Volume is constant, so only the
    prices matter to the baselines under test.
    """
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
    """Entering BTC at the first next open pays one fee on a turnover of 1.0.

    Equity is the final close over the entry open, less that one fee, and
    no later day trades, so holding never leaks extra costs.
    """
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

    # 0.999 is 1 - fee_rate: the single entry fee is the only cost paid.
    assert equity == pytest.approx(final_close / first_fill_price * 0.999)
    assert results["turnover"].iloc[0] == pytest.approx(1.0)
    assert results["turnover"].iloc[1:].to_numpy() == pytest.approx(
        np.zeros(len(results) - 1), abs=1e-12
    )


def test_buy_and_hold_uses_the_configured_shared_slippage_model() -> None:
    """Buy-and-hold pays the fee plus a fixed half-spread on entry only.

    The 0.0005 slippage (5 bps) shows the baseline uses the shared cost
    model, not a fee-only shortcut that would flatter it against the agent.
    """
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
    """The 50/50 baseline trades at entry and the first open of each month.

    The expected dates are worked out from the calendar: the entry fill,
    then every fill whose decision day fell in an earlier month. Each one
    restores a BTC weight of 0.5, and no other day trades.
    """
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


def test_equal_weight_rebalance_trades_back_from_drifted_weights() -> None:
    """The February rebalance trades exactly the overnight-drifted excess.

    Turnover is worked by hand from the drifted BTC weight, and fee and
    slippage are proportional to it, so the baseline neither rebalances
    from stale 50/50 weights nor charges costs on days it does not trade.
    """
    dates = pd.date_range("2020-01-30", periods=35, freq="D", tz="UTC")
    results = monthly_equal_weight(
        _market(dates),
        dates,
        fee_rate=0.001,
        slippage_model="fixed_bps",
        slippage_bps=5.0,
    )

    # BTC rises 1% a day against flat ETH (open equals the same day's close,
    # so all of the move is overnight), so the BTC share has drifted above
    # one half when the February fill happens.
    february_fill = pd.Timestamp("2020-02-01", tz="UTC")
    previous_btc = results["btc_weight"].shift(1).loc[february_fill]
    # BTC weight after a 1% gain: w * 1.01 / (w * 1.01 + (1 - w)).
    drifted_btc = previous_btc * 1.01 / (1 + previous_btc * 0.01)

    assert drifted_btc > 0.5
    # Turnover counts both legs: selling the excess BTC and buying the same
    # amount of ETH, hence twice the gap to one half.
    assert results.loc[february_fill, "turnover"] == pytest.approx(
        2 * (drifted_btc - 0.5)
    )
    # Both assets pay the same fixed half-spread, so the shared cost model
    # reduces to turnover times (fee + spread) on every day.
    assert results["fee"].to_numpy() == pytest.approx(
        0.001 * results["turnover"].to_numpy()
    )
    assert results["slippage"].to_numpy() == pytest.approx(
        0.0005 * results["turnover"].to_numpy()
    )


@pytest.mark.parametrize("strategy", [buy_and_hold_btc, monthly_equal_weight])
@pytest.mark.parametrize(
    "bad_dates",
    [
        pytest.param(lambda d: d[:1], id="single-date"),
        pytest.param(lambda d: d[:0], id="empty"),
        pytest.param(lambda d: d[[0, 1, 1, 2]], id="duplicate"),
        pytest.param(lambda d: d[::-1], id="descending"),
        pytest.param(lambda d: d.delete(2), id="gap"),
    ],
)
def test_dates_must_be_consecutive_daily_rows(strategy, bad_dates) -> None:
    """Fewer than two consecutive daily dates are rejected by both baselines.

    The axes are the strategy and the malformed date list (single, empty,
    duplicated, descending or with a gap). A fill needs the next day's open,
    so these must fail loudly rather than simulate a broken calendar.
    """
    dates = pd.date_range("2020-01-30", periods=6, freq="D", tz="UTC")

    with pytest.raises(ValueError, match="at least two consecutive daily"):
        strategy(_market(dates), bad_dates(dates))


@pytest.mark.parametrize("strategy", [buy_and_hold_btc, monthly_equal_weight])
@pytest.mark.parametrize("shift_days", [-1, 1])
def test_market_must_cover_every_requested_date(strategy, shift_days) -> None:
    """Dates outside the market's range are rejected by both baselines.

    The axes are the strategy and a one-day shift earlier or later, which
    leaves one requested day without a bar. The run must fail rather than
    silently price a missing day.
    """
    dates = pd.date_range("2020-01-30", periods=6, freq="D", tz="UTC")
    shifted = dates + pd.Timedelta(days=shift_days)

    with pytest.raises(ValueError, match="cover every requested date"):
        strategy(_market(dates), shifted)


def test_a_market_missing_a_coin_is_reported_if_validation_is_skipped(
    monkeypatch,
) -> None:
    """A market without ETH rows raises a clear ValueError.

    Validation is stubbed out so the strategy's own coverage check is the
    one that fires, instead of a bare KeyError from a missing coin.
    """
    # validate_ohlcv normally rejects this first; the strategy still has to
    # fail clearly rather than with a bare KeyError.
    monkeypatch.setattr(
        "advisor.baselines.strategies.validate_ohlcv", lambda _data: None
    )
    dates = pd.date_range("2020-01-30", periods=6, freq="D", tz="UTC")
    market = _market(dates)
    btc_only = market[market["symbol"] == MARKET_SYMBOLS[0]]

    with pytest.raises(ValueError, match="cover every requested date"):
        buy_and_hold_btc(btc_only, dates)


@pytest.mark.parametrize(
    ("first_date_position", "defined"), [(4, False), (5, True)]
)
def test_corwin_schultz_needs_one_full_window_before_the_first_decision(
    first_date_position, defined
) -> None:
    """Corwin-Schultz slippage needs a full trailing window before day one.

    The axis is the position of the first decision day: position 4 has too
    little leading data for the 5-day window and raises, while position 5
    has enough and runs. The run must fail rather than guess a rate.
    """
    window = 5
    market = random_market(30, seed=1)
    # Four decision days give three fills; the last day has no next open.
    dates = daily_index(30)[first_date_position : first_date_position + 4]

    def run():
        """Run buy-and-hold on these dates with Corwin-Schultz slippage."""
        return buy_and_hold_btc(
            market,
            dates,
            slippage_model="corwin_schultz",
            slippage_window=window,
        )

    if defined:
        assert len(run()) == 3
    else:
        with pytest.raises(ValueError, match="slippage rates are undefined"):
            run()


def test_entry_slippage_uses_only_bars_up_to_the_decision_day() -> None:
    """The entry slippage ignores the fill day's bar and uses bars up to t.

    Inflating the fill-day high must not change the cost; if it did, the
    baseline would be using look-ahead information the agent never has.
    """
    window = 5
    market = random_market(60, seed=1)
    # Decision day 30 leaves far more than one window of leading data.
    dates = daily_index(60)[30:35]
    is_btc = market["symbol"] == MARKET_SYMBOLS[0]

    def decision_day_rate(frame: pd.DataFrame) -> float:
        """Return the BTC Corwin-Schultz rate on the decision day directly."""
        btc = frame[is_btc].set_index("timestamp")
        rates = slippage_rates(
            btc["high"], btc["low"], "corwin_schultz", window=window
        )
        return float(rates.loc[dates[0]])

    def entry_slippage(frame: pd.DataFrame) -> float:
        """Return the slippage buy_and_hold_btc charges on its entry."""
        results = buy_and_hold_btc(
            frame,
            dates,
            slippage_model="corwin_schultz",
            slippage_window=window,
        )
        return float(results["slippage"].iloc[0])

    # Make the fill day (the day after the decision) far more volatile; the
    # entry cost must not notice.
    wider = market.copy()
    wider.loc[is_btc & (market["timestamp"] == dates[1]), "high"] *= 1.5

    expected = decision_day_rate(market)
    assert expected > 0
    assert entry_slippage(market) == pytest.approx(expected)
    assert entry_slippage(wider) == pytest.approx(expected)
