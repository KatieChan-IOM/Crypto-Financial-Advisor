"""Plot training-window equity curves for random and constant policies.

A check of the trading environment before any learning: constant-BTC must
equal buy-and-hold from the first fill, otherwise the script stops. Reads the
frozen training window only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from advisor.config import ExperimentConfig, load_config
from advisor.data import load_configured_snapshot, select_dates
from advisor.env import CryptoAllocEnv
from advisor.eval.rollout import rollout_policy
from advisor.features import FoldScaler, compute_features

ROOT = Path(__file__).parents[1]
ACTION_NAMES = ("Cash", "100% BTC", "100% ETH", "50/50")


def main() -> None:
    """Plot one curve per constant action and a random policy.

    Raises SystemExit if the constant-BTC curve does not equal
    buy-and-hold; the plot is then not written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports") / "trading_env_sanity.png",
    )
    args = parser.parse_args()

    config = load_config(ROOT / "configs" / "proto.yaml")
    market = load_configured_snapshot(config, ROOT / "data" / "snapshots")
    training_market = select_dates(
        market, config.window.data_start, config.window.train_end
    )
    features = compute_features(training_market)
    train_features = select_dates(
        features, config.window.train_start, config.window.train_end
    )
    scaled = FoldScaler().fit(train_features).transform_frame(train_features)

    # Every policy runs the same whole-window episode, so the curves are
    # comparable and 100% BTC can be checked against buy-and-hold below.
    curves: dict[str, list[float]] = {}
    entry_costs: dict[str, float] = {}
    for action, name in enumerate(ACTION_NAMES):
        env = _make_env(config, scaled, training_market)
        env.reset(seed=config.seed)
        curves[name], entry_costs[name] = _run_policy(env, action)

    random_env = _make_env(config, scaled, training_market)
    random_env.reset(seed=config.seed)
    # Seeding the action space (not just the environment) makes the random
    # policy, and so its curve, repeatable.
    random_env.action_space.seed(config.seed)
    curves["Random"], _ = _run_policy(random_env, None)

    # The check runs before anything is written: a plot of an environment
    # that fails its own sanity test could be mistaken for a valid one.
    _check_buy_and_hold(
        curves["100% BTC"][-1],
        training_market,
        pd.DatetimeIndex(scaled.index),
        entry_costs["100% BTC"],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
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
    figure.savefig(args.output, dpi=150)
    plt.close(figure)
    print(f"Saved equity curves to {args.output}")


def _make_env(
    config: ExperimentConfig, features: pd.DataFrame, market: pd.DataFrame
) -> CryptoAllocEnv:
    """Build a deterministic whole-window environment."""
    # One episode over the whole window, so each curve is directly comparable.
    return CryptoAllocEnv.from_config(
        config,
        features,
        market,
        episode_length=len(features) - 1,
        random_start=False,
    )


def _run_policy(
    env: CryptoAllocEnv, action: int | None
) -> tuple[list[float], float]:
    """Equity curve and the first step's fee plus slippage."""
    rollout = rollout_policy(_EnvironmentPolicy(env, action), env)
    equity = np.concatenate(([1.0], np.cumprod(1.0 + rollout.daily_returns)))
    return equity.tolist(), float(rollout.costs[0])


class _EnvironmentPolicy:
    """Policy that ignores observations: a fixed action, or random if None.

    Implements ActionPolicy so rollout_policy can run it;
    num_timesteps is there only to satisfy that protocol.
    """

    num_timesteps = 0

    def __init__(self, env: CryptoAllocEnv, action: int | None) -> None:
        """Hold the environment (for its seeded action space) and the action.

        action is an index into the environment's four allocations;
        None draws one at random each step. The sampler belongs to the
        same environment so seeding its action space makes the run repeatable.
        """
        self.env = env
        self.action = action

    def predict(
        self, observation: np.ndarray, deterministic: bool = False
    ) -> tuple[np.int64, None]:
        """Return the fixed action, or a sample from the (seeded) env space."""
        del observation, deterministic
        selected_action = (
            self.env.action_space.sample()
            if self.action is None
            else self.action
        )
        return np.int64(selected_action), None


def _check_buy_and_hold(
    final_equity: float,
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    entry_cost: float,
) -> None:
    """Stop if constant-BTC differs from buy-and-hold from the first fill.

    dates are the decision days. The first fill is the next day's open and
    the last mark is the final decision day's close, so the expected equity is
    last_close / first_fill_open * (1 - entry_cost): the entry fee and
    slippage are the only cost of a position that never trades again.
    SystemExit carries the mismatch message.
    """
    btc = market[market["symbol"] == "BTC/USDT"].set_index("timestamp")
    first_fill = dates[0] + pd.Timedelta(days=1)
    first_fill_open = btc["open"].loc[[first_fill]].to_numpy(dtype=float)[0]
    last_close = btc["close"].loc[[dates[-1]]].to_numpy(dtype=float)[0]
    expected = last_close / first_fill_open * (1 - entry_cost)
    if not np.isclose(final_equity, expected, rtol=1e-9):
        raise SystemExit(
            f"Constant-BTC equity {final_equity:.6f} does not match "
            f"buy-and-hold {expected:.6f}; fix the environment first."
        )
    print(f"Constant-BTC equals buy-and-hold: {final_equity:.6f}")


if __name__ == "__main__":
    main()
