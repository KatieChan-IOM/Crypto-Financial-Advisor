"""Synthetic market builders and evaluation helpers for diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from advisor.config import WARMUP_DAYS, ExperimentConfig
from advisor.data.validation import MARKET_SYMBOLS
from advisor.env import CryptoAllocEnv
from advisor.eval import PerformanceMetrics
from advisor.eval.rollout import ActionPolicy, evaluate_policy
from advisor.features import FoldScaler, compute_features

TRAIN_DAYS = 578


def make_segment(
    days: int, seed: int, signal: float, scaler: FoldScaler | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, FoldScaler]:
    market = make_market(days + WARMUP_DAYS, seed, signal)
    features = compute_features(market)
    fitted_scaler = FoldScaler().fit(features) if scaler is None else scaler
    scaled = fitted_scaler.transform_frame(features)
    return market, features, scaled, fitted_scaler


def make_market(days: int, seed: int, signal: float) -> pd.DataFrame:
    """Make BTC AR(1) returns with optional signal and noisy ETH returns."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2017-08-17", periods=days, freq="D", tz="UTC")
    frames = []
    for symbol in MARKET_SYMBOLS:
        coefficient = signal if symbol == MARKET_SYMBOLS[0] else 0.0
        noise = rng.normal(0.0, 0.03, days)
        returns = np.zeros(days)
        for index in range(1, days):
            returns[index] = coefficient * returns[index - 1] + noise[index]
        close = 100.0 * np.exp(np.cumsum(returns))
        open_prices = np.concatenate(([100.0], close[:-1]))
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
