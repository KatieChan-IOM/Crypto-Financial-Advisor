"""Tests for the per-day validation paths saved with every run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advisor.baselines import buy_and_hold_btc, monthly_equal_weight
from advisor.eval import PolicyRollout, calculate_metrics
from advisor.eval.stats import (
    default_block_length,
    sharpe_difference_test,
    sharpe_ratio,
    sharpe_standard_error,
)
from advisor.training.daily import (
    DAILY_COLUMNS,
    POLICY_STRATEGY,
    build_daily_paths,
    paired_sharpe_tests,
    read_daily_paths,
    strategy_returns,
    strategy_statistics,
    write_daily_paths,
)
from advisor.training.summary import PairedSharpeTest, StrategyStatistics
from tests.helpers import daily_index, random_market


def _rollout(steps: int) -> PolicyRollout:
    """Return a policy rollout alternating between BTC and cash."""
    actions = np.array([1, 0] * steps)[:steps]
    weights = np.column_stack([(actions == 1).astype(float), np.zeros(steps)])
    return PolicyRollout(
        daily_returns=np.linspace(-0.01, 0.02, steps),
        turnover=np.ones(steps),
        costs=np.full(steps, 0.002),
        weights=weights,
        observations=np.zeros((steps, 15), dtype=np.float32),
        actions=actions.astype(np.int64),
    )


def _baselines(days: int) -> dict[str, pd.DataFrame]:
    """Return both baselines over days decision days of a random market.

    Each frame has days - 1 rows, indexed by fill date. Slippage is off, so
    no estimation warm-up is needed.
    """
    market = random_market(days, seed=1)
    dates = daily_index(days)
    return {
        "buy_and_hold_btc": buy_and_hold_btc(
            market, dates, slippage_model="none"
        ),
        "equal_weight_btc_eth": monthly_equal_weight(
            market, dates, slippage_model="none"
        ),
    }


def test_daily_frame_has_one_row_per_strategy_and_day():
    """The long frame holds the policy first, then each baseline, per day.

    Only the policy has an action; weights, costs and returns are copied
    unchanged from the rollout and the baseline frames.
    """
    baselines = _baselines(6)
    fill_dates = baselines["buy_and_hold_btc"].index
    rollout = _rollout(len(fill_dates))

    frame = build_daily_paths(fill_dates, rollout, baselines)

    assert list(frame.columns) == list(DAILY_COLUMNS)
    assert frame["strategy"].tolist() == (
        [POLICY_STRATEGY] * 5
        + ["buy_and_hold_btc"] * 5
        + ["equal_weight_btc_eth"] * 5
    )
    policy = frame[frame["strategy"] == POLICY_STRATEGY]
    np.testing.assert_array_equal(policy["action"], rollout.actions)
    np.testing.assert_allclose(
        policy["cash_weight"], 1.0 - rollout.weights.sum(axis=1)
    )
    np.testing.assert_array_equal(policy["costs"], rollout.costs)
    assert (
        frame.loc[frame["strategy"] != POLICY_STRATEGY, "action"].isna().all()
    )
    held = frame[frame["strategy"] == "buy_and_hold_btc"]
    np.testing.assert_array_equal(
        held["portfolio_return"],
        baselines["buy_and_hold_btc"]["portfolio_return"],
    )
    np.testing.assert_array_equal(
        held["costs"], baselines["buy_and_hold_btc"]["total_costs"]
    )
    assert list(held["date"]) == list(fill_dates)


def test_mismatched_dates_are_rejected():
    """A rollout or baseline that does not match the fill dates is refused."""
    baselines = _baselines(6)
    fill_dates = baselines["buy_and_hold_btc"].index

    with pytest.raises(ValueError, match="one entry per rollout step"):
        build_daily_paths(fill_dates, _rollout(3), baselines)
    with pytest.raises(ValueError, match="must cover exactly fill_dates"):
        build_daily_paths(
            fill_dates + pd.Timedelta(days=1),
            _rollout(len(fill_dates)),
            baselines,
        )


def test_written_paths_reproduce_the_metrics_exactly(tmp_path):
    """Reading the CSV back gives the same series, so the same metrics.

    Floats are written at full precision and dates as UTC days; the policy's
    metrics recomputed from the file equal those from the rollout.
    """
    baselines = _baselines(6)
    fill_dates = baselines["buy_and_hold_btc"].index
    rollout = _rollout(len(fill_dates))
    frame = build_daily_paths(fill_dates, rollout, baselines)
    path = tmp_path / "daily.csv"

    write_daily_paths(frame, path)
    loaded = read_daily_paths(path)

    assert loaded["date"].dt.tz is not None
    assert str(loaded["date"].dt.tz) == "UTC"
    assert loaded["action"].dtype == "Int64"
    pd.testing.assert_frame_equal(loaded, frame, check_dtype=False)
    policy = loaded[loaded["strategy"] == POLICY_STRATEGY]
    assert calculate_metrics(
        policy["portfolio_return"].to_numpy(),
        policy["turnover"].to_numpy(),
        policy["costs"].to_numpy(),
        policy[["btc_weight", "eth_weight"]].to_numpy(),
    ) == calculate_metrics(
        rollout.daily_returns,
        rollout.turnover,
        rollout.costs,
        rollout.weights,
    )


def test_strategy_returns_are_in_date_order_and_unknown_names_fail():
    """Returns come back sorted by date; an unknown strategy is an error."""
    baselines = _baselines(6)
    fill_dates = baselines["buy_and_hold_btc"].index
    rollout = _rollout(len(fill_dates))
    frame = build_daily_paths(fill_dates, rollout, baselines)

    shuffled = frame.sample(frac=1, random_state=0)

    np.testing.assert_array_equal(
        strategy_returns(shuffled, POLICY_STRATEGY), rollout.daily_returns
    )
    with pytest.raises(ValueError, match="no daily rows"):
        strategy_returns(frame, "momentum")


def _cash_baseline(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Return a baseline frame that stays in cash: zero return every day."""
    zeros = np.zeros(len(index))
    return pd.DataFrame(
        {
            "portfolio_return": zeros,
            "turnover": zeros,
            "total_costs": zeros,
            "cash_weight": np.ones(len(index)),
            "btc_weight": zeros,
            "eth_weight": zeros,
        },
        index=index,
    )


def test_strategy_statistics_describe_each_strategy_and_skip_constant_ones():
    """Every strategy gets a return; only varying ones get Sharpe numbers.

    The cash baseline never moves, so its cumulative return is 0 and its
    Sharpe fields are None. The policy's interval contains its Sharpe ratio
    and the statistics repeat exactly (the resampling seed is fixed).
    """
    baselines = _baselines(30)
    fill_dates = baselines["buy_and_hold_btc"].index
    rollout = _rollout(len(fill_dates))
    frame = build_daily_paths(
        fill_dates,
        rollout,
        {**baselines, "cash": _cash_baseline(fill_dates)},
    )

    statistics = strategy_statistics(frame)

    assert set(statistics) == {
        POLICY_STRATEGY,
        "buy_and_hold_btc",
        "equal_weight_btc_eth",
        "cash",
    }
    policy = statistics[POLICY_STRATEGY]
    assert policy.cumulative_return == pytest.approx(
        np.prod(1 + rollout.daily_returns) - 1
    )
    assert policy.sharpe == pytest.approx(sharpe_ratio(rollout.daily_returns))
    assert policy.sharpe_standard_error == pytest.approx(
        sharpe_standard_error(rollout.daily_returns)
    )
    assert policy.sharpe_ci_low < policy.sharpe < policy.sharpe_ci_high
    assert statistics["cash"] == StrategyStatistics(
        0.0, None, None, None, None
    )
    assert strategy_statistics(frame) == statistics


def test_paired_tests_compare_the_policy_with_each_varying_baseline():
    """The policy is tested against every baseline that has a Sharpe ratio.

    A cash baseline has none, so it is left out; the others get the
    Ledoit-Wolf difference, standard error and p-value, which are repeatable.
    """
    baselines = _baselines(30)
    fill_dates = baselines["buy_and_hold_btc"].index
    frame = build_daily_paths(
        fill_dates,
        _rollout(len(fill_dates)),
        {**baselines, "cash": _cash_baseline(fill_dates)},
    )

    tests = paired_sharpe_tests(frame)

    assert set(tests) == {"buy_and_hold_btc", "equal_weight_btc_eth"}
    held = tests["buy_and_hold_btc"]
    direct = sharpe_difference_test(
        strategy_returns(frame, POLICY_STRATEGY),
        strategy_returns(frame, "buy_and_hold_btc"),
        block_length=default_block_length(len(fill_dates)),
        seed=0,
        n_boot=999,
    )
    assert held == PairedSharpeTest(
        direct.difference, direct.standard_error, direct.p_value
    )
    assert 0 < held.p_value <= 1
    assert paired_sharpe_tests(frame) == tests


def test_paired_tests_are_empty_when_the_policy_never_trades():
    """A policy that stays in cash has no Sharpe ratio: nothing is tested."""
    baselines = _baselines(30)
    fill_dates = baselines["buy_and_hold_btc"].index
    idle = PolicyRollout(
        daily_returns=np.zeros(len(fill_dates)),
        turnover=np.zeros(len(fill_dates)),
        costs=np.zeros(len(fill_dates)),
        weights=np.zeros((len(fill_dates), 2)),
        observations=np.zeros((len(fill_dates), 15), dtype=np.float32),
        actions=np.zeros(len(fill_dates), dtype=np.int64),
    )

    frame = build_daily_paths(fill_dates, idle, baselines)

    assert paired_sharpe_tests(frame) == {}
    assert strategy_statistics(frame)[POLICY_STRATEGY].sharpe is None
