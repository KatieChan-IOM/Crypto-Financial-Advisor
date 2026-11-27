"""Check SB3 PPO on planted-signal and pure-noise synthetic markets.

A learner that finds the planted AR(1) signal out of sample, and nothing in
pure noise, is behaving sensibly. This is a diagnostic only: it reads no
project data, writes no ledger row and counts as no trial.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.config import ExperimentConfig
from advisor.env import CryptoAllocEnv
from advisor.reproducibility import seed_everything
from advisor.synthetic import (
    evaluate_synthetic_policy,
    make_segments,
    median_or_none,
)
from advisor.training.model import build_ppo

# (name, BTC lag-1 autocorrelation) for each synthetic market.
SCENARIOS = (("planted_signal", 0.3), ("pure_noise", 0.0))


def train_sb3(
    config: ExperimentConfig,
    features: pd.DataFrame,
    market: pd.DataFrame,
    seed: int,
    timesteps: int,
) -> PPO:
    """Train SB3 PPO from config on one market.

    Args:
        config: Experiment config (PPO settings and environment).
        features: Scaled features of the training segment.
        market: OHLCV market of the training segment.
        seed: Seed for the global RNGs and the model.
        timesteps: Requested budget; PPO rounds it up to whole rollouts.

    Returns:
        The trained model.
    """
    seed_everything(seed)
    vector_env = DummyVecEnv(
        [
            lambda: CryptoAllocEnv.from_config(
                config, features, market, random_start=True
            )
            for _ in range(config.ppo.n_envs)
        ]
    )
    try:
        model = build_ppo(config, vector_env, seed=seed)
        model.learn(total_timesteps=timesteps)
    finally:
        vector_env.close()
    return model


def run_trial(
    config: ExperimentConfig,
    scenario: str,
    signal: float,
    seed: int,
    timesteps: int,
    oos_segments: int,
) -> dict[str, Any]:
    """Train on one synthetic market and evaluate in and out of sample.

    Args:
        config: Experiment config.
        scenario: Scenario name, copied into the result.
        signal: BTC lag-1 autocorrelation (0 for pure noise).
        seed: Run seed; see make_segments for the market seeds.
        timesteps: Requested training budget.
        oos_segments: Number of held-out segments.

    Returns:
        The scenario, seed, trained steps, in-sample and per-segment
        out-of-sample metrics, and the median out-of-sample Sharpe ratio
        (None if no segment's Sharpe ratio is defined).
    """
    (market, _, scaled, _), tests = make_segments(seed, signal, oos_segments)
    model = train_sb3(config, scaled, market, seed, timesteps)
    in_sample = evaluate_synthetic_policy(model, config, scaled, market)
    out_of_sample = [
        evaluate_synthetic_policy(model, config, test_scaled, test_market)
        for test_market, _, test_scaled, _ in tests
    ]
    return {
        "scenario": scenario,
        "seed": seed,
        "trained_timesteps": model.num_timesteps,
        "in_sample": in_sample,
        "out_of_sample": out_of_sample,
        "median_oos_sharpe": median_or_none(
            result["sharpe"] for result in out_of_sample
        ),
    }


def run_synthetic_check(
    config: ExperimentConfig,
    seeds: list[int],
    timesteps: int,
    oos_segments: int,
) -> dict[str, Any]:
    """Run every scenario for every seed and build the JSON report.

    Returns:
        The report: a notice that this is not a trial, the requested
        budget, the reward, the config hash and one result per run
        (planted signal for every seed, then pure noise).
    """
    results = [
        run_trial(config, scenario, signal, seed, timesteps, oos_segments)
        for scenario, signal in SCENARIOS
        for seed in seeds
    ]
    return {
        "notice": "Synthetic diagnostic only; not a project-data trial.",
        "requested_timesteps": timesteps,
        "reward": config.reward,
        "config_hash": config.config_hash,
        "results": results,
    }
