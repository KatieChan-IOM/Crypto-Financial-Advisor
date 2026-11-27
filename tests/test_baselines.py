"""Baselines through the shared execution engine and cost model."""

import numpy as np
import pandas as pd
import pytest

from advisor.baselines import (
    buy_and_hold_btc,
    buy_and_hold_eth,
    hold_cash,
    monthly_equal_weight,
    monthly_static_mix,
    random_policy_draws,
    scheduled_allocation,
)
from advisor.config import EnvSettings
from advisor.costs import slippage_rates
from advisor.data.validation import MARKET_SYMBOLS
from advisor.env import CryptoAllocEnv
from tests.helpers import (
    daily_index,
    market_frame,
    ohlc,
    random_market,
    zero_features,
)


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


def test_buy_and_hold_eth_mirrors_btc_on_the_other_coin() -> None:
    """Holding ETH enters once and then earns ETH's price ratio, less one fee.

    In the test market ETH is flat, so after the single 0.1% entry fee the
    equity is exactly 0.999 and no later day trades or earns anything.
    """
    dates = pd.date_range("2020-01-30", periods=10, freq="D", tz="UTC")

    results = buy_and_hold_eth(_market(dates), dates, fee_rate=0.001)

    assert float(np.prod(1 + results["portfolio_return"])) == pytest.approx(
        0.999
    )
    assert results["turnover"].iloc[0] == pytest.approx(1.0)
    assert results["turnover"].iloc[1:].to_numpy() == pytest.approx(0.0)
    assert (results["btc_weight"] == 0).all()
    assert results["eth_weight"].to_numpy() == pytest.approx(1.0)


def test_hold_cash_never_trades_and_never_earns() -> None:
    """Cash has zero return, turnover, cost and risky weight every day."""
    dates = pd.date_range("2020-01-30", periods=10, freq="D", tz="UTC")

    results = hold_cash(
        _market(dates),
        dates,
        fee_rate=0.01,
        slippage_model="fixed_bps",
        slippage_bps=50.0,
    )

    assert len(results) == 9
    for column in ("portfolio_return", "turnover", "total_costs"):
        assert (results[column] == 0).all()
    assert (results["cash_weight"] == 1).all()
    assert (results[["btc_weight", "eth_weight"]] == 0).all().all()


def _random_draws(**overrides):
    """Run a few seeded random policies on a 30-day random market.

    Slippage is a fixed 5 bps, so every trade pays a visible cost, and the
    keyword arguments replace any default (draws, seed, switch_probability).
    """
    market = random_market(30, seed=2)
    settings = {
        "draws": 4,
        "seed": 3,
        "slippage_model": "fixed_bps",
        "slippage_bps": 5.0,
        **overrides,
    }
    return market, random_policy_draws(market, daily_index(30), **settings)


def test_random_policy_draws_have_one_row_per_draw_and_step() -> None:
    """Arrays are (draws, steps) with a trailing asset axis for weights.

    Thirty decision days give 29 steps. Actions are the four allocation
    indices, and the draws are seeded: the same seed repeats exactly and
    another differs.
    """
    _, first = _random_draws()
    _, again = _random_draws()
    _, other = _random_draws(seed=4)

    assert first.actions.shape == (4, 29)
    assert first.daily_returns.shape == (4, 29)
    assert first.turnover.shape == (4, 29)
    assert first.costs.shape == (4, 29)
    assert first.weights.shape == (4, 29, 2)
    assert set(np.unique(first.actions)) <= {0, 1, 2, 3}
    np.testing.assert_array_equal(first.actions, again.actions)
    np.testing.assert_array_equal(first.daily_returns, again.daily_returns)
    assert not np.array_equal(first.actions, other.actions)


@pytest.mark.parametrize(
    ("switch_probability", "expected_change_share"),
    [(1.0, 0.75), (0.5, 0.375), (0.0, 0.0)],
)
def test_switch_probability_sets_how_often_a_random_policy_changes_action(
    switch_probability: float, expected_change_share: float
) -> None:
    """A fresh uniform draw changes the action 3 times in 4.

    So the share of days on which the action changes is p * 3 / 4 for a
    switching probability p; with p = 0 every draw keeps its first action.
    """
    _, drawn = _random_draws(draws=400, switch_probability=switch_probability)

    changed = np.mean(drawn.actions[:, 1:] != drawn.actions[:, :-1])

    assert changed == pytest.approx(expected_change_share, abs=0.03)
    if switch_probability == 0.0:
        assert (drawn.actions == drawn.actions[:, :1]).all()


@pytest.mark.parametrize("fill_delay", [0, 1, 2])
def test_random_policies_match_the_environment_for_the_same_actions(
    fill_delay: int,
) -> None:
    """Each draw earns what the environment pays for the same actions.

    The random baseline and the trained policy must be priced by the same
    engine: replaying a draw's actions in CryptoAllocEnv gives identical
    returns, turnover, costs and weights, slippage included, whatever the
    fill delay.
    """
    market, drawn = _random_draws(
        draws=3, switch_probability=0.6, fill_delay=fill_delay
    )
    settings = EnvSettings(
        slippage_model="fixed_bps",
        slippage_bps=5.0,
        fill_delay=fill_delay,
        episode_length=29,
    )
    for draw in range(3):
        env = CryptoAllocEnv(
            zero_features(daily_index(30)),
            market,
            settings=settings,
            random_start=False,
        )
        env.reset(seed=0)
        for step, action in enumerate(drawn.actions[draw]):
            _, _, _, _, info = env.step(np.int64(action))
            assert info["portfolio_return"] == pytest.approx(
                drawn.daily_returns[draw, step], abs=1e-15
            )
            assert info["turnover"] == pytest.approx(
                drawn.turnover[draw, step], abs=1e-15
            )
            assert info["fee"] + info["slippage"] == pytest.approx(
                drawn.costs[draw, step], abs=1e-15
            )
            np.testing.assert_allclose(
                info["weights"], drawn.weights[draw, step], atol=1e-15
            )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"draws": 0}, "draws must be a positive integer"),
        ({"draws": 2.0}, "draws must be a positive integer"),
        ({"seed": -1}, "seed must be a non-negative integer"),
        ({"switch_probability": 1.5}, "switch_probability must be between"),
        ({"switch_probability": -0.1}, "switch_probability must be between"),
    ],
)
def test_random_policy_draws_reject_invalid_settings(overrides, message):
    """A bad draw count, seed or switching probability is refused."""
    with pytest.raises(ValueError, match=message):
        _random_draws(**overrides)


def test_a_constant_schedule_matches_buy_and_hold_exactly() -> None:
    """Scheduling 100% BTC every day is the buy-and-hold baseline.

    The schedule runs through the same engine, so every return, turnover and
    cost equals buy_and_hold_btc's, slippage included.
    """
    market = random_market(40, seed=5)
    dates = daily_index(40)
    schedule = np.tile([1.0, 0.0], (39, 1))
    settings = {"slippage_model": "fixed_bps", "slippage_bps": 5.0}

    scheduled = scheduled_allocation(market, dates, schedule, **settings)
    held = buy_and_hold_btc(market, dates, **settings)

    pd.testing.assert_frame_equal(scheduled, held)


def test_nan_rows_hold_the_portfolio_and_let_it_drift() -> None:
    """A NaN row trades nothing; the previous position keeps drifting.

    Enter 50/50 on day one, then hold: later days have zero turnover and
    the BTC weight moves with prices (BTC grows, ETH is flat) instead of
    being reset to 0.5.
    """
    dates = pd.date_range("2020-01-30", periods=8, freq="D", tz="UTC")
    schedule = np.full((7, 2), np.nan)
    schedule[0] = [0.5, 0.5]

    results = scheduled_allocation(_market(dates), dates, schedule)

    assert results["turnover"].iloc[0] == pytest.approx(1.0)
    assert (results["turnover"].iloc[1:] == 0).all()
    assert (results["btc_weight"].diff().iloc[2:] > 0).all()
    assert results["btc_weight"].iloc[-1] > 0.5


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        (np.zeros((5, 2)), "one row of two weights per decision day"),
        (np.zeros((6, 3)), "one row of two weights per decision day"),
        (np.tile([-0.1, 0.5], (6, 1)), "NaN or long-or-cash"),
        (np.tile([0.7, 0.7], (6, 1)), "NaN or long-or-cash"),
        (np.tile([np.nan, 0.5], (6, 1)), "NaN or long-or-cash"),
    ],
)
def test_scheduled_weights_must_be_one_long_or_cash_row_per_decision_day(
    schedule, message
) -> None:
    """Wrong shapes, short or leveraged weights and half-NaN rows raise."""
    dates = pd.date_range("2020-01-30", periods=7, freq="D", tz="UTC")

    with pytest.raises(ValueError, match=message):
        scheduled_allocation(_market(dates), dates, schedule)


def test_a_delayed_buy_and_hold_enters_one_day_later() -> None:
    """With fill_delay 1 buy-and-hold enters at the open of the third day.

    The first day's return is zero (still in cash), the single fee is paid at
    the delayed entry, and equity is the final close over the entry open less
    that fee. Delaying changes nothing else about holding.
    """
    dates = pd.date_range("2020-01-30", periods=35, freq="D", tz="UTC")
    market = _market(dates)

    delayed = buy_and_hold_btc(market, dates, fee_rate=0.001, fill_delay=1)

    assert delayed["turnover"].iloc[0] == 0.0
    assert delayed["portfolio_return"].iloc[0] == 0.0
    assert delayed["turnover"].iloc[1] == pytest.approx(1.0)
    entry_open = market.loc[
        (market["timestamp"] == dates[2])
        & (market["symbol"] == MARKET_SYMBOLS[0]),
        "open",
    ].item()
    final_close = market.loc[
        (market["timestamp"] == dates[-1])
        & (market["symbol"] == MARKET_SYMBOLS[0]),
        "close",
    ].item()
    equity = float(np.prod(1 + delayed["portfolio_return"].to_numpy()))
    assert equity == pytest.approx(final_close / entry_open * 0.999)


def test_a_delayed_monthly_rebalance_fills_one_day_later() -> None:
    """Rebalances move one fill later, and so does the entry.

    The decision on a month's last day fills at the first open of the next
    month without a delay, and at the second open with one.
    """
    dates = pd.date_range("2020-01-30", periods=35, freq="D", tz="UTC")
    market = _market(dates)

    plain = monthly_equal_weight(market, dates)
    delayed = monthly_equal_weight(market, dates, fill_delay=1)

    plain_fills = plain.index[plain["turnover"] > 1e-12]
    delayed_fills = delayed.index[delayed["turnover"] > 1e-12]
    assert list(delayed_fills) == [
        date + pd.Timedelta(days=1) for date in plain_fills
    ]


def test_a_delayed_schedule_executes_each_row_one_step_later() -> None:
    """Row i of a schedule is decided at close i and executed at step i + 1.

    Scheduling BTC on day 0 and cash on day 1 with a delay of 1: the BTC
    order fills on step 1 and the cash order on step 2; step 0 trades
    nothing.
    """
    dates = pd.date_range("2020-01-30", periods=8, freq="D", tz="UTC")
    schedule = np.full((7, 2), np.nan)
    schedule[0] = [1.0, 0.0]
    schedule[1] = [0.0, 0.0]

    results = scheduled_allocation(
        _market(dates), dates, schedule, fill_delay=1
    )

    assert results["turnover"].iloc[:3].to_numpy() == pytest.approx(
        [0.0, 1.0, 1.0]
    )
    assert results["btc_weight"].iloc[1] > 0.99
    assert results["btc_weight"].iloc[2] == 0.0


@pytest.mark.parametrize("fill_delay", [-1, 1.0, True])
def test_fill_delay_must_be_a_non_negative_integer(fill_delay) -> None:
    """A negative, fractional or boolean delay is refused."""
    dates = pd.date_range("2020-01-30", periods=6, freq="D", tz="UTC")

    with pytest.raises(ValueError, match="fill_delay must be a non-negative"):
        buy_and_hold_btc(_market(dates), dates, fill_delay=fill_delay)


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


def test_static_mix_holds_its_weights_and_rebalances_monthly() -> None:
    """A 30/20 mix enters once, drifts, and trades again only at month
    starts; the equal-weight baseline is the 50/50 case of the same rule.
    """
    market = random_market(70, seed=8)
    dates = daily_index(70)

    mix = monthly_static_mix(market, dates, np.array([0.3, 0.2]))
    equal = monthly_equal_weight(market, dates)
    half = monthly_static_mix(market, dates, np.array([0.5, 0.5]))

    pd.testing.assert_frame_equal(equal, half)
    np.testing.assert_allclose(
        mix[["btc_weight", "eth_weight"]].iloc[0], [0.3, 0.2], atol=0.05
    )
    traded = mix.index[mix["turnover"] > 0]
    assert traded[0] == dates[1]
    assert all(day.day == 1 for day in traded[1:])
    assert (mix["cash_weight"] > 0.4).all()


@pytest.mark.parametrize(
    "weights", [[0.6, 0.6], [-0.1, 0.5], [0.5], [np.nan, 0.1]]
)
def test_static_mix_refuses_weights_that_are_not_long_or_cash(weights):
    """Leverage, shorting, a wrong length or NaN are refused."""
    with pytest.raises(ValueError, match="long-or-cash"):
        monthly_static_mix(
            random_market(10), daily_index(10), np.array(weights)
        )
