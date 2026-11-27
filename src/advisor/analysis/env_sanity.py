"""Training-window equity curves for constant and random policies.

A check of the trading environment before any learning: holding 100% BTC
for the whole window must equal buy-and-hold from the first fill, net of the
entry cost. Reads the training window only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from advisor.config import ExperimentConfig
from advisor.data import select_dates
from advisor.env import CryptoAllocEnv
from advisor.eval.rollout import rollout_policy
from advisor.features import FoldScaler, compute_features

# One name per action, in action order.
ACTION_NAMES = ("Cash", "100% BTC", "100% ETH", "50/50")


@dataclass(frozen=True)
class SanityRun:
    """Equity curves of the sanity run and what checking them needs.

    Attributes:
        curves: Equity per day (starting at 1) for each constant action
            and "Random".
        btc_entry_cost: Fee plus slippage of the 100% BTC first fill.
        market: The training-window market the curves were run on.
        decision_days: The days a decision was made.
    """

    curves: dict[str, list[float]]
    btc_entry_cost: float
    market: pd.DataFrame
    decision_days: pd.DatetimeIndex


def run_sanity(config: ExperimentConfig, market: pd.DataFrame) -> SanityRun:
    """Run each constant action and a seeded random policy over training.

    Every policy runs the same whole-window episode, so the curves are
    comparable and 100% BTC can be checked against buy-and-hold.

    Args:
        config: Experiment config (window, costs and seed).
        market: Long OHLCV data covering the training window and warm-up.
    """
    training_market = select_dates(
        market, config.window.data_start, config.window.train_end
    )
    features = select_dates(
        compute_features(training_market),
        config.window.train_start,
        config.window.train_end,
    )
    scaled = FoldScaler().fit(features).transform_frame(features)

    curves: dict[str, list[float]] = {}
    btc_entry_cost = 0.0
    for action, name in enumerate(ACTION_NAMES):
        curves[name], entry_cost = _run_policy(
            _whole_window_env(config, scaled, training_market), action, config
        )
        if name == "100% BTC":
            btc_entry_cost = entry_cost
    curves["Random"], _ = _run_policy(
        _whole_window_env(config, scaled, training_market), None, config
    )
    return SanityRun(
        curves=curves,
        btc_entry_cost=btc_entry_cost,
        market=training_market,
        decision_days=pd.DatetimeIndex(scaled.index),
    )


def check_buy_and_hold(
    final_equity: float,
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    entry_cost: float,
) -> float:
    """Check constant-BTC equity against buy-and-hold from the first fill.

    The first fill is the open after the first decision day and the last
    mark is the final decision day's close. A position that never trades
    again pays only its entry fee and slippage, so the expected equity is
    last_close / first_fill_open * (1 - entry_cost).

    Args:
        final_equity: Final equity of the constant 100% BTC policy.
        market: Long OHLCV data including BTC/USDT.
        dates: The decision days.
        entry_cost: Fee plus slippage of the first fill.

    Returns:
        The expected (and matching) equity.

    Raises:
        ValueError: If final_equity differs from buy-and-hold.
    """
    btc = market[market["symbol"] == "BTC/USDT"].set_index("timestamp")
    first_fill = dates[0] + pd.Timedelta(days=1)
    first_fill_open = btc["open"].loc[[first_fill]].to_numpy(dtype=float)[0]
    last_close = btc["close"].loc[[dates[-1]]].to_numpy(dtype=float)[0]
    expected = float(last_close / first_fill_open * (1 - entry_cost))
    if not np.isclose(final_equity, expected, rtol=1e-9):
        raise ValueError(
            f"Constant-BTC equity {final_equity:.6f} does not match "
            f"buy-and-hold {expected:.6f}; fix the environment first."
        )
    return expected


def plot_equity_curves(curves: dict[str, list[float]], output: Path) -> None:
    """Save one line per policy to output, creating its folder."""
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5))
    for name, equity in curves.items():
        axis.plot(np.arange(len(equity)), equity, label=name)
    axis.set(
        title="Trading environment sanity run — training window",
        xlabel="Trading days",
        ylabel="Equity (initial = 1)",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _whole_window_env(
    config: ExperimentConfig, features: pd.DataFrame, market: pd.DataFrame
) -> CryptoAllocEnv:
    """Build a deterministic environment whose one episode is the window."""
    return CryptoAllocEnv.from_config(
        config,
        features,
        market,
        episode_length=len(features) - 1,
        random_start=False,
    )


def _run_policy(
    env: CryptoAllocEnv, action: int | None, config: ExperimentConfig
) -> tuple[list[float], float]:
    """Return the equity curve and the first step's fee plus slippage.

    action None samples from the environment's action space, which is
    seeded with config.seed so the random curve is repeatable.
    """
    env.reset(seed=config.seed)
    if action is None:
        env.action_space.seed(config.seed)
    rollout = rollout_policy(_FixedOrRandomPolicy(env, action), env)
    equity = np.concatenate(([1.0], np.cumprod(1.0 + rollout.daily_returns)))
    return equity.tolist(), float(rollout.costs[0])


class _FixedOrRandomPolicy:
    """Policy that ignores observations: a fixed action, or random if None.

    Implements ActionPolicy so rollout_policy can run it; num_timesteps
    exists only to satisfy that protocol.
    """

    num_timesteps = 0

    def __init__(self, env: CryptoAllocEnv, action: int | None) -> None:
        """Hold the environment (for its seeded action space) and action."""
        self.env = env
        self.action = action

    def predict(
        self, observation: np.ndarray, deterministic: bool = False
    ) -> tuple[np.int64, None]:
        """Return the fixed action, or a sample from the env's action space."""
        del observation, deterministic
        if self.action is None:
            return np.int64(self.env.action_space.sample()), None
        return np.int64(self.action), None
