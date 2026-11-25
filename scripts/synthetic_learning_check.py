"""Check SB3 PPO on planted-signal and pure-noise synthetic markets.

A learner that finds the planted AR(1) signal out of sample, and nothing in
pure noise, is behaving sensibly. This is a diagnostic only: it reads no
project data, writes no ledger row and counts as no trial.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor._validation import validate_seed
from advisor.config import REWARD_TYPES, ExperimentConfig, load_config
from advisor.env import CryptoAllocEnv
from advisor.reproducibility import seed_everything
from advisor.synthetic import (
    TRAIN_DAYS,
    evaluate_synthetic_policy,
    make_segment,
)
from advisor.training.model import build_ppo

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Train SB3 PPO per scenario and seed, then print or save a JSON report.

    --timesteps is the requested budget; the trained steps are rounded up
    to whole rollouts and reported per run. A relative --output is taken
    from the current directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    parser.add_argument("--oos-segments", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reward", choices=REWARD_TYPES)
    args = parser.parse_args()
    if args.timesteps < 1 or args.oos_segments < 1:
        parser.error("--timesteps and --oos-segments must be positive")
    try:
        for seed in args.seeds:
            validate_seed(seed)
    except ValueError as exc:
        parser.error(str(exc))

    # Same single-thread setting as real runs so results do not depend on the
    # machine's core count.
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
    """Train on one synthetic market and evaluate in and out of sample.

    The training segment is seeded 100 + seed and each held-out segment
    gets its own seed from 200 + oos_segments * seed + index, so training
    and test markets are different draws. Held-out segments are scaled with
    the training scaler. signal is the BTC return autocorrelation
    (0 for pure noise). median_oos_sharpe skips segments whose Sharpe
    ratio is undefined and is None if all are.
    """
    # Different offsets make each held-out market a fresh draw that training
    # never saw, and the oos_segments * seed term keeps neighbouring
    # seeds' held-out sets disjoint.
    market, _train_features, scaled, scaler = make_segment(
        TRAIN_DAYS, 100 + seed, signal
    )
    tests = [
        make_segment(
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
    try:
        model = build_ppo(config, vector_env, seed=seed)
        model.learn(total_timesteps=timesteps)
    finally:
        vector_env.close()
    in_sample = evaluate_synthetic_policy(model, config, scaled, market)
    out_of_sample = [
        evaluate_synthetic_policy(model, config, test_scaled, test_market)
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
            float(statistics.median(defined_sharpes))
            if defined_sharpes
            else None
        ),
    }


if __name__ == "__main__":
    main()
