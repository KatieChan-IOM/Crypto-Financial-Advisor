"""Synthetic market builders and evaluation helpers for diagnostics.

These markets exist only to check the learning pipeline: one has a planted
signal, the other is pure noise. They are never project data and never
produce ledger trials.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable

import numpy as np
import pandas as pd

from advisor.config import WARMUP_DAYS, ExperimentConfig
from advisor.data.validation import MARKET_SYMBOLS
from advisor.env import CryptoAllocEnv
from advisor.eval import PerformanceMetrics
from advisor.eval.rollout import ActionPolicy, evaluate_policy
from advisor.features import FoldScaler, compute_features

# Days in the real training window (2017-10-16 to 2019-05-17), so a synthetic
# segment gives the agent as much data as the project's does.
TRAIN_DAYS = 578

# (market, features, scaled features, scaler), as make_segment returns.
Segment = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, FoldScaler]


def make_segments(
    seed: int, signal: float, test_count: int
) -> tuple[Segment, list[Segment]]:
    """Build one training segment and test_count held-out segments.

    Args:
        seed: Run seed. Training uses 100 + seed; test segment i uses
            200 + test_count * seed + i.
        signal: BTC lag-1 autocorrelation to plant (0 for pure noise).
        test_count: Number of held-out segments.

    Returns:
        The training segment and the held-out segments, each TRAIN_DAYS
        long. Held-out segments reuse the training scaler.
    """
    # Different offsets make each held-out market a draw training never saw,
    # and the test_count * seed term keeps neighbouring seeds' held-out sets
    # disjoint. The synthetic check and the PPO cross-check share this, so
    # for a given seed they see identical markets.
    training = make_segment(TRAIN_DAYS, 100 + seed, signal)
    tests = [
        make_segment(
            TRAIN_DAYS, 200 + test_count * seed + index, signal, training[3]
        )
        for index in range(test_count)
    ]
    return training, tests


def median_or_none(values: Iterable[float | None]) -> float | None:
    """Return the median of the values that are not None, or None if none.

    An undefined Sharpe ratio (a policy whose returns never vary) is None,
    and is skipped rather than counted as zero.
    """
    defined = [value for value in values if value is not None]
    return float(statistics.median(defined)) if defined else None


def make_segment(
    days: int, seed: int, signal: float, scaler: FoldScaler | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, FoldScaler]:
    """Build a market, its features and its scaled features for days days.

    The market has days + WARMUP_DAYS bars: the features drop the warm-up,
    the market keeps it for the slippage window.

    Args:
        scaler: None fits a new FoldScaler (a training segment); a given
            scaler is applied unchanged (a held-out segment), so none of its
            statistics leak into the scaling.

    Returns:
        (market, features, scaled, scaler).
    """
    market = make_market(days + WARMUP_DAYS, seed, signal)
    features = compute_features(market)
    fitted_scaler = FoldScaler().fit(features) if scaler is None else scaler
    scaled = fitted_scaler.transform_frame(features)
    return market, features, scaled, fitted_scaler


def make_market(days: int, seed: int, signal: float) -> pd.DataFrame:
    """Make BTC AR(1) returns with optional signal and noisy ETH returns.

    Daily log returns are Gaussian noise (3% std); BTC's also carry signal
    times the previous return, ETH's do not. The same seed always gives the
    same market, and signal=0 gives the pure-noise market from the same
    draws. Each open equals the previous close (no overnight gaps), and the
    high-low range is random and unrelated to returns.

    Args:
        days: Number of UTC days, starting 2017-08-17.
        seed: Seed of the one generator behind every draw.
        signal: BTC lag-1 autocorrelation to plant.

    Returns:
        Long OHLCV data for BTC and ETH.
    """
    rng = np.random.default_rng(seed)
    # One generator drives every draw below in a fixed order, so a seed
    # always gives the same market. Reordering the draws would change every
    # synthetic market, and with it the diagnostics already recorded.
    timestamps = pd.date_range("2017-08-17", periods=days, freq="D", tz="UTC")
    frames = []
    for symbol in MARKET_SYMBOLS:
        coefficient = signal if symbol == MARKET_SYMBOLS[0] else 0.0
        noise = rng.normal(0.0, 0.03, days)
        # AR(1) is a recurrence, so it cannot be vectorised. The first
        # return stays 0, so every market starts at exactly 100.
        returns = np.zeros(days)
        for index in range(1, days):
            returns[index] = coefficient * returns[index - 1] + noise[index]
        close = 100.0 * np.exp(np.cumsum(returns))
        # Open equals the previous close: crypto trades around the clock,
        # so there are no overnight gaps (see the next-open fill limitation
        # in docs/methods.md).
        open_prices = np.concatenate(([100.0], close[:-1]))
        # Random padding makes high >= max(open, close) and
        # low <= min(open, close) hold by construction, and carries no
        # information about returns, so the spread estimator has no signal.
        spread = rng.uniform(0.002, 0.02, days)
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "symbol": symbol,
                    "open": open_prices,
                    "high": np.maximum(open_prices, close) * (1 + spread),
                    "low": np.minimum(open_prices, close) * (1 - spread),
                    "close": close,
                    "volume": rng.lognormal(5, 0.3, days),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def evaluate_synthetic_policy(
    model: ActionPolicy,
    config: ExperimentConfig,
    scaled: pd.DataFrame,
    market: pd.DataFrame,
) -> dict[str, float | None]:
    """Run model deterministically over a whole segment and report it.

    One episode starts at the first row of scaled and covers every day
    (len(scaled) - 1 fills), with the fees and slippage of config.
    Returns annualised return, Sharpe ratio, maximum drawdown, turnover and
    total costs; the Sharpe ratio is None when returns do not vary, for
    example for a policy that stays in cash.
    """
    env = CryptoAllocEnv.from_config(
        config,
        scaled,
        market,
        episode_length=len(scaled) - 1,
        random_start=False,
    )
    try:
        metrics: PerformanceMetrics = evaluate_policy(model, env)
    finally:
        env.close()
    return {
        "annualized_return": metrics.annualized_return,
        "sharpe": metrics.sharpe,
        "max_drawdown": metrics.max_drawdown,
        "turnover": metrics.turnover,
        "total_costs": metrics.total_costs,
    }
