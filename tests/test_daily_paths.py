"""Tests for the per-day validation paths saved with every run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advisor.baselines import buy_and_hold_btc, monthly_equal_weight
from advisor.eval import PolicyRollout, calculate_metrics
from advisor.training.daily import (
    DAILY_COLUMNS,
    POLICY_STRATEGY,
    build_daily_paths,
    read_daily_paths,
    strategy_returns,
    write_daily_paths,
)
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
