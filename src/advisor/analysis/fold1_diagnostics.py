"""Descriptive fold-1 diagnostics: exposure-matched reference and power.

Neither result ranks or selects a policy; both describe what the fold-1
evidence can and cannot show.

Exposure-matched reference
    The policy held risky assets on only part of the validation days, in a
    rising market, so trailing buy-and-hold BTC is partly mechanical. Each
    run is compared with a monthly-rebalanced static mix holding the run's
    own average BTC and ETH weights: the same average exposure without any
    timing. Beating it is evidence of timing skill; trailing it is not
    explained by exposure alone.

Power of the sealed test
    H1 is a one-sided Ledoit-Wolf test against three baselines with Holm
    correction. The fold-1 standard error of the policy's Sharpe difference
    with buy-and-hold BTC is rescaled from the 92 validation days to the
    sealed path's length, and turned into the minimum annualised Sharpe
    difference the sealed test would detect with 80% power. It is a
    planning estimate: it assumes the sealed period's returns behave like
    fold 1's.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advisor.baselines import ExecutionSettings, monthly_static_mix
from advisor.config import load_config
from advisor.eval.stats import (
    default_block_length,
    minimum_detectable_difference,
    rescaled_standard_error,
    sharpe_difference_test,
    sharpe_ratio,
)
from advisor.training.daily import DAILY_FILE, read_daily_paths
from advisor.training.fold import prepare_fold_data

# The sealed path: about 24 three-month test blocks from 17 August 2020
# (Preliminary Report, Section 3.4), about six years of daily returns.
SEALED_PATH_DAYS = 6 * 365
H1_COMPARISONS = 3
POWER = 0.8
ALPHA = 0.05
BENCHMARK = "buy_and_hold_btc"
POLICY = "ppo"
_SEED = 20261127
_BOOTSTRAPS = 999


def _strategy(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return one strategy's rows in date order."""
    rows = frame.loc[frame["strategy"] == name].sort_values("date")
    if rows.empty:
        raise ValueError(f"daily frame has no {name} rows")
    return rows


def average_holdings(frame: pd.DataFrame) -> np.ndarray:
    """Return the policy's mean [BTC, ETH] close weights over its days."""
    rows = _strategy(frame, POLICY)
    return rows[["btc_weight", "eth_weight"]].to_numpy(dtype=float).mean(0)


def exposure_matched_comparison(
    frame: pd.DataFrame,
    market: pd.DataFrame,
    decision_dates: pd.DatetimeIndex,
    settings: ExecutionSettings,
) -> dict[str, float]:
    """Compare one run with the static mix of its own average holdings.

    Args:
        frame: The run's validation_daily.csv as read by read_daily_paths.
        market: Validation market data.
        decision_dates: The validation feature dates the run decided on;
            the mix decides on the same days, so both earn the same returns'
            days.
        settings: The run's fees, slippage and fill delay.

    Returns:
        The average weights, both Sharpe ratios and cumulative returns.

    Raises:
        ValueError: If the mix does not cover the run's fill days.
    """
    policy = _strategy(frame, POLICY)
    weights = average_holdings(frame)
    mix = monthly_static_mix(market, decision_dates, weights, **settings)
    if len(mix) != len(policy):
        raise ValueError("the static mix must cover the run's fill days")
    policy_returns = policy["portfolio_return"].to_numpy(dtype=float)
    mix_returns = mix["portfolio_return"].to_numpy(dtype=float)
    return {
        "average_btc_weight": float(weights[0]),
        "average_eth_weight": float(weights[1]),
        "policy_sharpe": sharpe_ratio(policy_returns),
        "matched_sharpe": sharpe_ratio(mix_returns),
        "policy_return": float(np.prod(1 + policy_returns) - 1),
        "matched_return": float(np.prod(1 + mix_returns) - 1),
    }


def difference_standard_error(frame: pd.DataFrame) -> float:
    """Return the annualised SE of the policy-minus-BTC Sharpe difference."""
    policy = _strategy(frame, POLICY)["portfolio_return"].to_numpy(float)
    btc = _strategy(frame, BENCHMARK)["portfolio_return"].to_numpy(float)
    return sharpe_difference_test(
        policy,
        btc,
        block_length=default_block_length(len(policy)),
        seed=_SEED,
        n_boot=_BOOTSTRAPS,
        alternative="greater",
    ).standard_error


def power_summary(frames: Mapping[str, pd.DataFrame]) -> dict[str, float]:
    """Turn the runs' fold-1 standard errors into a sealed-test MDE.

    The median run's standard error over its validation days is rescaled
    to SEALED_PATH_DAYS and passed to minimum_detectable_difference
    (one-sided, Holm over H1_COMPARISONS baselines).

    Raises:
        ValueError: If frames is empty.
    """
    if not frames:
        raise ValueError("at least one run is needed")
    errors = [difference_standard_error(frame) for frame in frames.values()]
    days = {len(_strategy(frame, POLICY)) for frame in frames.values()}
    if len(days) != 1:
        raise ValueError("every run must cover the same number of days")
    observed_days = days.pop()
    median_error = float(np.median(errors))
    sealed_error = rescaled_standard_error(
        median_error, observed_days, SEALED_PATH_DAYS
    )
    return {
        "runs": len(errors),
        "validation_days": observed_days,
        "median_difference_standard_error": median_error,
        "min_difference_standard_error": float(np.min(errors)),
        "max_difference_standard_error": float(np.max(errors)),
        "sealed_path_days": SEALED_PATH_DAYS,
        "sealed_difference_standard_error": sealed_error,
        "minimum_detectable_difference": minimum_detectable_difference(
            sealed_error,
            alpha=ALPHA,
            power=POWER,
            alternative="greater",
            comparisons=H1_COMPARISONS,
        ),
        "minimum_detectable_difference_single_test": (
            minimum_detectable_difference(
                sealed_error, alpha=ALPHA, power=POWER, alternative="greater"
            )
        ),
    }


def run_fold1_diagnostics(
    bundle: str | Path, snapshot_dir: str | Path
) -> dict[str, Any]:
    """Build the diagnostics report for every run in an evidence bundle.

    Each run's own config.yaml (fees, slippage, fill delay, window) and
    validation_daily.csv are read from bundle/runs/<run id>, and its
    validation data is rebuilt from the frozen snapshot.

    Raises:
        ValueError: If the bundle holds no runs.
    """
    runs_dir = Path(bundle) / "runs"
    run_dirs = sorted(path for path in runs_dir.iterdir() if path.is_dir())
    if not run_dirs:
        raise ValueError(f"no runs in {runs_dir}")
    frames: dict[str, pd.DataFrame] = {}
    exposure: dict[str, dict[str, float]] = {}
    for run_dir in run_dirs:
        config = load_config(run_dir / "config.yaml")
        data = prepare_fold_data(config, snapshot_dir)
        settings: ExecutionSettings = {
            "fee_rate": config.fee_rate,
            "slippage_model": config.slippage_model,
            "slippage_bps": config.slippage_bps,
            "slippage_window": config.slippage_window,
            "fill_delay": config.fill_delay,
        }
        frame = read_daily_paths(run_dir / DAILY_FILE)
        frames[run_dir.name] = frame
        exposure[run_dir.name] = {
            "seed": config.seed,
            **exposure_matched_comparison(
                frame,
                data.validation_market,
                pd.DatetimeIndex(data.validation_features.index),
                settings,
            ),
        }
    gaps = [
        item["policy_sharpe"] - item["matched_sharpe"]
        for item in exposure.values()
    ]
    return {
        "notice": "Descriptive only: nothing here ranks or selects a policy.",
        "exposure_matched": {
            "runs": exposure,
            "median_policy_sharpe": float(
                np.median(
                    [item["policy_sharpe"] for item in exposure.values()]
                )
            ),
            "median_matched_sharpe": float(
                np.median(
                    [item["matched_sharpe"] for item in exposure.values()]
                )
            ),
            "median_sharpe_gap": float(np.median(gaps)),
            "runs_beating_matched": int(sum(gap > 0 for gap in gaps)),
        },
        "power": power_summary(frames),
    }
