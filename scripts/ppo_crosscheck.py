"""Compare the scratch PPO with SB3 on synthetic signal and noise markets."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.agents import ActionPolicy, PPOAgent
from advisor.config import ExperimentConfig, load_config
from advisor.env import ACTION_COUNT, OBSERVATION_SIZE, CryptoAllocEnv
from advisor.features import FoldScaler
from advisor.reproducibility import seed_everything

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7, 8, 9)
TIMESTEPS = 10_000
OOS_SEGMENTS = 3
SCENARIOS = (("planted_signal", 0.3), ("pure_noise", 0.0))
SHARPE_TOLERANCE = 0.5
SyntheticSegment = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, FoldScaler]
Evaluation = Callable[
    [ActionPolicy, ExperimentConfig, pd.DataFrame, pd.DataFrame],
    dict[str, float | None],
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    config = load_config(ROOT / "configs" / "proto.yaml")
    started = time.perf_counter()
    rollout_size = config.ppo.n_steps * config.ppo.n_envs
    actual_timesteps = rollout_size * (
        (TIMESTEPS + rollout_size - 1) // rollout_size
    )
    runs = []
    for scenario, signal in SCENARIOS:
        for seed in SEEDS:
            print(
                f"Training {scenario}, seed {seed}: SB3 and scratch PPO",
                file=sys.stderr,
                flush=True,
            )
            runs.append(_run_pair(config, scenario, signal, seed))
    summary = _summarize(runs)
    agreement = _check_agreement(summary)
    report = {
        "notice": (
            "Synthetic PPO correctness cross-check only. SB3 remains the "
            "only source of reported results."
        ),
        "requested_timesteps": TIMESTEPS,
        "actual_timesteps_per_run": actual_timesteps,
        "seeds": list(SEEDS),
        "oos_segments_per_seed": OOS_SEGMENTS,
        "agreement_criterion": {
            "planted_signal": (
                "Both median OOS Sharpes > 0 and differ by no more than 0.5."
            ),
            "pure_noise": (
                "Each absolute median OOS Sharpe <= 0.5; median "
                "train-minus-OOS Sharpe gaps differ by no more than 0.5."
            ),
        },
        "runs": runs,
        "summary": summary,
        "agreement": agreement,
        "implementation_matches_sb3": _matches_sb3(runs),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output is None:
        print(rendered)
    else:
        output = args.output
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(f"{rendered}\n", encoding="utf-8")
        print(f"Saved synthetic cross-check to {output}")


def _run_pair(
    config: ExperimentConfig,
    scenario: str,
    signal: float,
    seed: int,
) -> dict[str, object]:
    from synthetic_learning_check import (
        TRAIN_DAYS,
        _evaluate,
        _make_segment,
    )

    training_market, _, training_features, scaler = _make_segment(
        TRAIN_DAYS, 100 + seed, signal
    )
    oos_segments = [
        _make_segment(
            TRAIN_DAYS,
            200 + OOS_SEGMENTS * seed + index,
            signal,
            scaler,
        )
        for index in range(OOS_SEGMENTS)
    ]

    sb3_model = _train_sb3(config, training_features, training_market, seed)
    scratch_model = _train_scratch(
        config, training_features, training_market, seed
    )
    return {
        "scenario": scenario,
        "seed": seed,
        "sb3": _evaluate_run(
            sb3_model,
            config,
            training_features,
            training_market,
            oos_segments,
            _evaluate,
        ),
        "scratch": _evaluate_run(
            scratch_model,
            config,
            training_features,
            training_market,
            oos_segments,
            _evaluate,
        ),
    }


def _train_sb3(
    config: ExperimentConfig,
    features: pd.DataFrame,
    market: pd.DataFrame,
    seed: int,
) -> ActionPolicy:
    seed_everything(seed)
    vector_env = DummyVecEnv(
        [
            lambda: CryptoAllocEnv.from_config(
                config, features, market, random_start=True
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
    try:
        model.learn(total_timesteps=TIMESTEPS)
    finally:
        vector_env.close()
    return model


def _train_scratch(
    config: ExperimentConfig,
    features: pd.DataFrame,
    market: pd.DataFrame,
    seed: int,
) -> ActionPolicy:
    seed_everything(seed)
    environments = [
        CryptoAllocEnv.from_config(config, features, market, random_start=True)
        for _ in range(config.ppo.n_envs)
    ]
    agent = PPOAgent(
        observation_size=OBSERVATION_SIZE,
        action_count=ACTION_COUNT,
        config=config.ppo,
        ent_coef=config.ppo.ent_coef,
        seed=seed,
    )
    try:
        agent.train(environments, TIMESTEPS)
    finally:
        for environment in environments:
            environment.close()
    return agent


def _evaluate_run(
    model: ActionPolicy,
    config: ExperimentConfig,
    training_features: pd.DataFrame,
    training_market: pd.DataFrame,
    oos_segments: list[SyntheticSegment],
    evaluate: Evaluation,
) -> dict[str, object]:
    in_sample = evaluate(model, config, training_features, training_market)
    oos_results = [
        evaluate(model, config, features, market)
        for market, _, features, _ in oos_segments
    ]
    oos_sharpes = [
        result["sharpe"]
        for result in oos_results
        if result["sharpe"] is not None
    ]
    median_oos = float(statistics.median(oos_sharpes)) if oos_sharpes else None
    in_sample_sharpe = in_sample["sharpe"]
    gap = (
        float(in_sample_sharpe - median_oos)
        if in_sample_sharpe is not None and median_oos is not None
        else None
    )
    return {
        "trained_timesteps": model.num_timesteps,
        "in_sample_sharpe": in_sample_sharpe,
        "oos_sharpes": oos_sharpes,
        "median_oos_sharpe": median_oos,
        "median_train_minus_oos_gap": gap,
    }


def _summarize(
    runs: list[dict[str, object]],
) -> dict[str, dict[str, dict[str, float | None]]]:
    summary = {}
    for scenario, _ in SCENARIOS:
        summary[scenario] = {}
        scenario_runs = [run for run in runs if run["scenario"] == scenario]
        for algorithm in ("sb3", "scratch"):
            results = [run[algorithm] for run in scenario_runs]
            sharpes = [
                result["median_oos_sharpe"]
                for result in results
                if result["median_oos_sharpe"] is not None
            ]
            gaps = [
                result["median_train_minus_oos_gap"]
                for result in results
                if result["median_train_minus_oos_gap"] is not None
            ]
            summary[scenario][algorithm] = {
                "median_oos_sharpe": (
                    float(statistics.median(sharpes)) if sharpes else None
                ),
                "median_train_minus_oos_gap": (
                    float(statistics.median(gaps)) if gaps else None
                ),
            }
    return summary


def _check_agreement(
    summary: dict[str, dict[str, dict[str, float | None]]],
) -> dict[str, bool]:
    signal = summary["planted_signal"]
    signal_sb3 = signal["sb3"]["median_oos_sharpe"]
    signal_scratch = signal["scratch"]["median_oos_sharpe"]
    signal_agrees = (
        signal_sb3 is not None
        and signal_scratch is not None
        and signal_sb3 > 0
        and signal_scratch > 0
        and abs(signal_sb3 - signal_scratch) <= SHARPE_TOLERANCE
    )

    noise = summary["pure_noise"]
    noise_sb3 = noise["sb3"]["median_oos_sharpe"]
    noise_scratch = noise["scratch"]["median_oos_sharpe"]
    sb3_gap = noise["sb3"]["median_train_minus_oos_gap"]
    scratch_gap = noise["scratch"]["median_train_minus_oos_gap"]
    noise_agrees = (
        noise_sb3 is not None
        and noise_scratch is not None
        and sb3_gap is not None
        and scratch_gap is not None
        and abs(noise_sb3) <= SHARPE_TOLERANCE
        and abs(noise_scratch) <= SHARPE_TOLERANCE
        and abs(sb3_gap - scratch_gap) <= SHARPE_TOLERANCE
    )
    return {
        "planted_signal": signal_agrees,
        "pure_noise": noise_agrees,
        "overall": signal_agrees and noise_agrees,
    }


def _matches_sb3(runs: list[dict[str, object]]) -> bool:
    return all(run["sb3"] == run["scratch"] for run in runs)


if __name__ == "__main__":
    main()
