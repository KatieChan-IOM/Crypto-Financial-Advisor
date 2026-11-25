"""Per-day validation results of one run, saved next to its metrics.

Summary metrics cannot give equity curves, confidence intervals, a paired
test against a baseline or a deflated Sharpe ratio: those need the daily
return series (and its skewness and kurtosis). Every run therefore writes the
validation days of the policy and of each baseline to one long CSV file, so
any of those can be computed later from the artefacts alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from advisor.eval import PolicyRollout

DAILY_FILE = "validation_daily.csv"
POLICY_STRATEGY = "ppo"
DAILY_COLUMNS = (
    "date",
    "strategy",
    "action",
    "portfolio_return",
    "turnover",
    "costs",
    "cash_weight",
    "btc_weight",
    "eth_weight",
)


def build_daily_paths(
    fill_dates: pd.DatetimeIndex,
    rollout: PolicyRollout,
    baseline_frames: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Return one long frame of the policy's and the baselines' daily rows.

    fill_dates holds the UTC day of each step's fill (the day the return is
    earned on), one per rollout step. Each baseline frame is as returned by
    the baseline strategies (indexed by fill date, with portfolio_return,
    turnover, total_costs and the three weights) and must cover exactly
    those days. The columns are DAILY_COLUMNS. Returns, turnover, costs and
    weights are fractions of portfolio value; weights are at the day's close
    and action (0 cash, 1 BTC, 2 ETH, 3 half and half) is set for the policy
    only.

    Raises:
        ValueError: If the rollout or a baseline does not match fill_dates.
    """
    fill_dates = pd.DatetimeIndex(fill_dates)
    if len(rollout.daily_returns) != len(fill_dates):
        raise ValueError("fill_dates must have one entry per rollout step")
    policy = pd.DataFrame(
        {
            "date": fill_dates,
            "strategy": POLICY_STRATEGY,
            "action": pd.array(rollout.actions, dtype="Int64"),
            "portfolio_return": rollout.daily_returns,
            "turnover": rollout.turnover,
            "costs": rollout.costs,
            "cash_weight": 1.0 - rollout.weights.sum(axis=1),
            "btc_weight": rollout.weights[:, 0],
            "eth_weight": rollout.weights[:, 1],
        }
    )
    frames = [policy]
    for name, frame in baseline_frames.items():
        if not frame.index.equals(fill_dates):
            raise ValueError(f"baseline {name} must cover exactly fill_dates")
        frames.append(
            pd.DataFrame(
                {
                    "date": fill_dates,
                    "strategy": name,
                    "action": pd.array([pd.NA] * len(frame), dtype="Int64"),
                    "portfolio_return": frame["portfolio_return"].to_numpy(),
                    "turnover": frame["turnover"].to_numpy(),
                    "costs": frame["total_costs"].to_numpy(),
                    "cash_weight": frame["cash_weight"].to_numpy(),
                    "btc_weight": frame["btc_weight"].to_numpy(),
                    "eth_weight": frame["eth_weight"].to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)[list(DAILY_COLUMNS)]


def write_daily_paths(frame: pd.DataFrame, path: str | Path) -> None:
    """Write the long daily frame as CSV with ISO dates (UTC days).

    Floats are written at full precision, so the series read back are
    identical to the ones the metrics were calculated from.
    """
    output = frame.copy()
    output["date"] = output["date"].dt.strftime("%Y-%m-%d")
    output.to_csv(path, index=False)


def read_daily_paths(path: str | Path) -> pd.DataFrame:
    """Read a file written by write_daily_paths, with UTC dates parsed.

    The action column is a nullable integer (empty for baselines).
    """
    frame = pd.read_csv(path, dtype={"action": "Int64"})
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    return frame


def strategy_returns(frame: pd.DataFrame, strategy: str) -> np.ndarray:
    """Return one strategy's daily net returns in date order.

    Raises:
        ValueError: If the strategy is not in the frame.
    """
    rows = frame.loc[frame["strategy"] == strategy].sort_values("date")
    if rows.empty:
        raise ValueError(f"no daily rows for strategy {strategy}")
    return rows["portfolio_return"].to_numpy(dtype=float)
