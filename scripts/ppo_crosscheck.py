"""Compare the scratch PPO with SB3 on synthetic signal and noise markets.

Both learners train from the same seed on the same synthetic data, then are
scored in and out of sample. The agreement criterion is fixed in advance (see
the report's agreement_criterion). It is a correctness check on SB3 only;
SB3 stays the sole source of reported results, and nothing here is a trial.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.config import ExperimentConfig, load_config
from advisor.crosscheck import PPOAgent
from advisor.env import ACTION_COUNT, OBSERVATION_SIZE, CryptoAllocEnv
from advisor.eval.rollout import ActionPolicy
from advisor.features import FoldScaler
from advisor.reproducibility import seed_everything
from advisor.synthetic import (
    TRAIN_DAYS,
    evaluate_synthetic_policy,
    make_segment,
)
from advisor.training.model import build_ppo

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7, 8, 9)
TIMESTEPS = 10_000
OOS_SEGMENTS = 3
SCENARIOS = (("planted_signal", 0.3), ("pure_noise", 0.0))
# Predeclared tolerance on Sharpe ratios (and noise gaps) for agreement.
SHARPE_TOLERANCE = 0.5
SyntheticSegment = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, FoldScaler]
Evaluation = Callable[
    [ActionPolicy, ExperimentConfig, pd.DataFrame, pd.DataFrame],
    dict[str, float | None],
]


def main() -> None:
    """Run every scenario and seed, then print or save the JSON report.

    The report holds each pair's metrics, the per-scenario medians, whether
    the predeclared agreement criterion holds and whether the two learners
    produced identical results (implementation_matches_sb3). A relative
    --output is resolved against the repository root.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    config = load_config(ROOT / "configs" / "proto.yaml")
    started = time.perf_counter()
    rollout_size = config.ppo.n_steps * config.ppo.n_envs
    # PPO only updates on whole rollouts, so the requested budget rounds up
    # to a multiple of the rollout size (10,000 requests train 10,240 steps).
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
    """Train and evaluate SB3 and the scratch PPO on one synthetic market."""
    # The same seed offsets as scripts/synthetic_learning_check.py, so for a
    # given seed both scripts see identical markets. Both learners get the
    # same training data and seed: any difference must come from the
    # implementation, not from the data.
    training_market, _, training_features, scaler = make_segment(
        TRAIN_DAYS, 100 + seed, signal
    )
    oos_segments = [
        make_segment(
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
            evaluate_synthetic_policy,
        ),
        "scratch": _evaluate_run(
            scratch_model,
            config,
            training_features,
            training_market,
            oos_segments,
            evaluate_synthetic_policy,
        ),
    }


def _train_sb3(
    config: ExperimentConfig,
    features: pd.DataFrame,
    market: pd.DataFrame,
    seed: int,
) -> ActionPolicy:
    """Train the SB3 PPO model built from the shared config."""
    # Both learners start from the same global RNG state.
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
    """Train the scratch PPO on environments identical to SB3's."""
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
    """Score a trained model in sample and on held-out synthetic segments.

    median_train_minus_oos_gap is the in-sample Sharpe less the median
    out-of-sample Sharpe, the overfitting measure used for pure noise. Sharpe
    ratios that are undefined (None) are skipped, and the median and gap
    are None if nothing remains.
    """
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
    # Medians, not means: a single seed's out-of-sample Sharpe has a standard
    # error of about 0.5 on these markets, so one run decides nothing.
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
    """Take each learner's median over seeds, per scenario.

    Undefined (None) medians and gaps are left out of the median, which
    is None if no seed defines one.
    """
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
    """Apply the predeclared agreement criterion to the summary medians.

    Planted signal: both learners' median out-of-sample Sharpe is positive
    and the two differ by at most SHARPE_TOLERANCE. Pure noise: each
    median is within SHARPE_TOLERANCE of zero and the two train-minus-OOS
    gaps differ by at most SHARPE_TOLERANCE. All bounds are inclusive, and
    an undefined statistic (None) fails its scenario.
    """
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
    """Whether the scratch PPO's results equal SB3's for every run.

    Exact equality, because the scratch PPO is built to reproduce SB3; unlike
    the agreement criterion this detects any numerical drift.
    """
    return all(run["sb3"] == run["scratch"] for run in runs)


if __name__ == "__main__":
    main()
