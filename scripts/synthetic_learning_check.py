"""Check SB3 PPO on planted-signal and pure-noise synthetic markets."""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.agents import ActionPolicy
from advisor.config import ExperimentConfig, load_config
from advisor.data.validation import MARKET_SYMBOLS
from advisor.env import CryptoAllocEnv
from advisor.eval import calculate_metrics
from advisor.features import FoldScaler, compute_features
from advisor.reproducibility import seed_everything

ROOT = Path(__file__).resolve().parents[1]
WARMUP_DAYS = 60
TRAIN_DAYS = 578


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    parser.add_argument("--oos-segments", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--reward",
        choices=("differential_sharpe", "volatility_penalized_return"),
    )
    args = parser.parse_args()
    if args.timesteps < 1 or args.oos_segments < 1:
        parser.error("--timesteps and --oos-segments must be positive")
    if any(not 0 <= seed <= 2**32 - 1 for seed in args.seeds):
        parser.error("seeds must be between 0 and 2**32 - 1")

    torch.set_num_threads(1)
    config = load_config(ROOT / "configs" / "proto.yaml")
    if args.reward is not None:
        config = replace(config, reward=args.reward)
    results = []
    for scenario, signal in (("planted_signal", 0.3), ("pure_noise", 0.0)):
        for seed in args.seeds:
            results.append(
                _run_trial(
                    config,
                    scenario,
                    signal,
                    seed,
                    args.timesteps,
                    args.oos_segments,
                )
            )

    report = {
        "notice": "Synthetic diagnostic only; not a project-data trial.",
        "requested_timesteps": args.timesteps,
        "reward": config.reward,
        "config_hash": config.config_hash,
        "results": results,
    }
    rendered = json.dumps(report, indent=2)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{rendered}\n", encoding="utf-8")
        print(f"Saved synthetic diagnostic to {args.output}")


def _run_trial(
    config: ExperimentConfig,
    scenario: str,
    signal: float,
    seed: int,
    timesteps: int,
    oos_segments: int,
) -> dict[str, object]:
    market, _train_features, scaled, scaler = _make_segment(
        TRAIN_DAYS, 100 + seed, signal
    )
    tests = [
        _make_segment(
            TRAIN_DAYS,
            200 + oos_segments * seed + index,
            signal,
            scaler,
        )
        for index in range(oos_segments)
    ]

    seed_everything(seed)
    vector_env = DummyVecEnv(
        [
            lambda: CryptoAllocEnv.from_config(
                config, scaled, market, random_start=True
            )
            for _ in range(config.ppo.n_envs)
        ]
    )
    model = PPO(
        "MlpPolicy",
        vector_env,
        policy_kwargs={"net_arch": list(config.ppo.net_arch)},
        learning_rate=config.ppo.learning_rate,
        n_steps=config.ppo.n_steps,
        batch_size=config.ppo.batch_size,
        n_epochs=config.ppo.n_epochs,
        gamma=config.ppo.gamma,
        clip_range=config.ppo.clip_range,
        ent_coef=config.ppo.ent_coef,
        seed=seed,
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=timesteps)
    vector_env.close()
    in_sample = _evaluate(model, config, scaled, market)
    out_of_sample = [
        _evaluate(model, config, test_scaled, test_market)
        for test_market, _, test_scaled, _ in tests
    ]
    defined_sharpes = [
        result["sharpe"]
        for result in out_of_sample
        if result["sharpe"] is not None
    ]
    return {
        "scenario": scenario,
        "seed": seed,
        "trained_timesteps": model.num_timesteps,
        "in_sample": in_sample,
        "out_of_sample": out_of_sample,
        "median_oos_sharpe": (
            statistics.median(defined_sharpes) if defined_sharpes else None
        ),
    }


def _make_segment(
    days: int, seed: int, signal: float, scaler: FoldScaler | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, FoldScaler]:
    market = _make_market(days + WARMUP_DAYS, seed, signal)
    features = compute_features(market)
    fitted_scaler = FoldScaler().fit(features) if scaler is None else scaler
    scaled = pd.DataFrame(
        fitted_scaler.transform(features),
        index=features.index,
        columns=features.columns,
    )
    return market, features, scaled, fitted_scaler


def _make_market(days: int, seed: int, signal: float) -> pd.DataFrame:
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


def _evaluate(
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
    observation, _ = env.reset(seed=0)
    returns = []
    turnovers = []
    costs = []
    weights = []
    truncated = False
    while not truncated:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, _, truncated, info = env.step(np.int64(action))
        returns.append(float(info["portfolio_return"]))
        turnovers.append(float(info["turnover"]))
        costs.append(float(info["fee"]) + float(info["slippage"]))
        weights.append(np.asarray(info["weights"], dtype=float))
    metrics = calculate_metrics(
        np.asarray(returns),
        np.asarray(turnovers),
        np.asarray(costs),
        np.asarray(weights),
    )
    return {
        "annualized_return": metrics.annualized_return,
        "sharpe": metrics.sharpe,
        "max_drawdown": metrics.max_drawdown,
        "turnover": metrics.turnover,
        "total_costs": metrics.total_costs,
    }


if __name__ == "__main__":
    main()
