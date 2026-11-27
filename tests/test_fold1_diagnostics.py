"""Tests for advisor.analysis.fold1_diagnostics.

Daily frames are built by hand in the validation_daily.csv layout so the
exposure-matched reference and the power estimate can be checked against
known inputs; the end-to-end report runs on a small bundle built on the
frozen snapshot.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advisor.analysis.fold1_diagnostics import (
    H1_COMPARISONS,
    SEALED_PATH_DAYS,
    average_holdings,
    exposure_matched_comparison,
    power_summary,
    run_fold1_diagnostics,
)
from advisor.baselines import (
    ExecutionSettings,
    buy_and_hold_btc,
    monthly_static_mix,
)
from advisor.config import load_config
from advisor.eval.stats import (
    minimum_detectable_difference,
    rescaled_standard_error,
)
from advisor.training.daily import DAILY_FILE
from advisor.training.fold import prepare_fold_data
from tests.helpers import daily_index, random_market

ROOT = Path(__file__).resolve().parents[1]

SETTINGS: ExecutionSettings = {
    "fee_rate": 0.001,
    "slippage_model": "fixed_bps",
    "slippage_bps": 3.0,
    "slippage_window": 30,
    "fill_delay": 0,
}


def _frame(policy: pd.DataFrame, btc: pd.DataFrame) -> pd.DataFrame:
    """Stack a policy and a BTC frame in the validation_daily.csv layout."""
    rows = []
    for name, source in (("ppo", policy), ("buy_and_hold_btc", btc)):
        rows.append(
            pd.DataFrame(
                {
                    "date": source.index,
                    "strategy": name,
                    "portfolio_return": source["portfolio_return"].to_numpy(),
                    "btc_weight": source["btc_weight"].to_numpy(),
                    "eth_weight": source["eth_weight"].to_numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _market_and_dates(days: int = 60, seed: int = 4):
    """A random market and its decision dates."""
    return random_market(days, seed=seed), daily_index(days)


def test_a_static_policy_matches_its_own_exposure_reference() -> None:
    """A policy that is itself a 40/10 static mix earns what its reference
    earns, so the exposure-matched gap is zero.
    """
    market, dates = _market_and_dates()
    policy = monthly_static_mix(
        market, dates, np.array([0.4, 0.1]), **SETTINGS
    )
    btc = monthly_static_mix(market, dates, np.array([1.0, 0.0]), **SETTINGS)
    frame = _frame(policy, btc)

    weights = average_holdings(frame)
    result = exposure_matched_comparison(frame, market, dates, SETTINGS)

    np.testing.assert_allclose(weights, [0.4, 0.1], atol=0.05)
    assert result["policy_sharpe"] == pytest.approx(
        result["matched_sharpe"], abs=0.15
    )
    assert result["average_btc_weight"] == pytest.approx(weights[0])


def test_a_frame_without_the_policy_is_refused() -> None:
    """The comparison needs the policy's rows."""
    market, dates = _market_and_dates()
    btc = monthly_static_mix(market, dates, np.array([1.0, 0.0]), **SETTINGS)
    frame = _frame(btc, btc)
    frame = frame.loc[frame["strategy"] != "ppo"]

    with pytest.raises(ValueError, match="no ppo rows"):
        average_holdings(frame)


def test_power_rescales_the_median_error_and_applies_holm() -> None:
    """The sealed-test MDE is the formula applied to the rescaled median SE,
    and the Holm-corrected value exceeds the single-test one.
    """
    market, dates = _market_and_dates(80, seed=6)
    btc = monthly_static_mix(market, dates, np.array([1.0, 0.0]), **SETTINGS)
    frames = {
        f"run{weight}": _frame(
            monthly_static_mix(
                market, dates, np.array([weight, 0.0]), **SETTINGS
            ),
            btc,
        )
        for weight in (0.3, 0.5, 0.7)
    }

    summary = power_summary(frames)

    expected_error = rescaled_standard_error(
        summary["median_difference_standard_error"],
        summary["validation_days"],
        SEALED_PATH_DAYS,
    )
    assert summary["runs"] == 3
    assert summary["sealed_difference_standard_error"] == pytest.approx(
        expected_error
    )
    assert summary["minimum_detectable_difference"] == pytest.approx(
        minimum_detectable_difference(
            expected_error, comparisons=H1_COMPARISONS
        )
    )
    assert (
        summary["minimum_detectable_difference"]
        > summary["minimum_detectable_difference_single_test"]
    )


def test_power_needs_runs_of_one_length() -> None:
    """No runs, or runs of different lengths, cannot be pooled."""
    market, dates = _market_and_dates()
    btc = monthly_static_mix(market, dates, np.array([1.0, 0.0]), **SETTINGS)
    half = monthly_static_mix(market, dates, np.array([0.5, 0.0]), **SETTINGS)
    short = _frame(half.iloc[:-5], btc.iloc[:-5])

    with pytest.raises(ValueError, match="at least one run"):
        power_summary({})
    with pytest.raises(ValueError, match="same number of days"):
        power_summary({"a": _frame(half, btc), "b": short})


def test_an_empty_bundle_is_refused(tmp_path) -> None:
    """A bundle with no run directories has nothing to describe."""
    (tmp_path / "runs").mkdir()

    with pytest.raises(ValueError, match="no runs"):
        run_fold1_diagnostics(tmp_path, tmp_path)


def test_a_mix_that_misses_the_runs_days_is_refused() -> None:
    """Decision dates that do not match the run's days cannot be compared."""
    market, dates = _market_and_dates()
    policy = monthly_static_mix(
        market, dates, np.array([0.4, 0.1]), **SETTINGS
    )
    frame = _frame(policy, policy)

    with pytest.raises(ValueError, match="cover the run's fill days"):
        exposure_matched_comparison(frame, market, dates[:-3], SETTINGS)


def test_the_report_covers_every_run_in_a_bundle(tmp_path) -> None:
    """A two-run bundle on the frozen snapshot gives one entry per run.

    The runs are static mixes written in the validation_daily.csv layout,
    so each one matches its own exposure reference and the median gap is
    close to zero.
    """
    config = load_config(ROOT / "configs" / "proto.yaml")
    snapshots = ROOT / "data" / "snapshots"
    data = prepare_fold_data(config, snapshots)
    dates = pd.DatetimeIndex(data.validation_features.index)
    btc = buy_and_hold_btc(data.validation_market, dates, **SETTINGS)
    for name, weights in (("a", [0.3, 0.2]), ("b", [0.6, 0.0])):
        run = tmp_path / "runs" / name
        run.mkdir(parents=True)
        shutil.copy(ROOT / "configs" / "proto.yaml", run / "config.yaml")
        mix = monthly_static_mix(
            data.validation_market, dates, np.array(weights), **SETTINGS
        )
        _frame(mix, btc).to_csv(run / DAILY_FILE, index=False)

    report = run_fold1_diagnostics(tmp_path, snapshots)

    assert set(report["exposure_matched"]["runs"]) == {"a", "b"}
    assert abs(report["exposure_matched"]["median_sharpe_gap"]) < 0.2
    assert report["power"]["runs"] == 2
    assert report["power"]["validation_days"] == len(dates) - 1
