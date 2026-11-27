"""Compare the scratch PPO with SB3 on synthetic signal and noise markets.

Both learners train from the same seed on the same synthetic data, then are
scored in and out of sample. The agreement criterion is fixed in advance
(AGREEMENT_CRITERION). It is a correctness check on SB3 only: SB3 stays the
sole source of reported results, and nothing here is a trial.

Medians, not means, summarise the runs: a single seed's out-of-sample
Sharpe ratio has a standard error of about 0.5 on these markets, so one run
decides nothing.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from advisor.analysis.synthetic_check import SCENARIOS, train_sb3
from advisor.config import ExperimentConfig
from advisor.crosscheck import PPOAgent
from advisor.env import ACTION_COUNT, OBSERVATION_SIZE, CryptoAllocEnv
from advisor.eval.rollout import ActionPolicy
from advisor.reproducibility import seed_everything
from advisor.synthetic import (
    Segment,
    evaluate_synthetic_policy,
    make_segments,
    median_or_none,
)

SEEDS = (7, 8, 9)
TIMESTEPS = 10_000
OOS_SEGMENTS = 3
# Predeclared tolerance on Sharpe ratios (and noise gaps) for agreement.
SHARPE_TOLERANCE = 0.5
AGREEMENT_CRITERION = {
    "planted_signal": (
        "Both median OOS Sharpes > 0 and differ by no more than 0.5."
    ),
    "pure_noise": (
        "Each absolute median OOS Sharpe <= 0.5; median "
        "train-minus-OOS Sharpe gaps differ by no more than 0.5."
    ),
}
LEARNERS = ("sb3", "scratch")

Evaluation = Callable[
    [ActionPolicy, ExperimentConfig, pd.DataFrame, pd.DataFrame],
    dict[str, float | None],
]
Summary = dict[str, dict[str, dict[str, float | None]]]


def run_crosscheck(
    config: ExperimentConfig,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train both learners for every scenario and seed and build the report.

    Args:
        config: Experiment config.
        progress: Called with a message before each run, if given.

    Returns:
        The report without timing: the notice, budgets, seeds, the
        agreement criterion, every run, the per-scenario medians, whether
        the criterion holds and whether the two learners matched exactly.
    """
    runs = []
    for scenario, signal in SCENARIOS:
        for seed in SEEDS:
            if progress is not None:
                progress(f"Training {scenario}, seed {seed}: SB3 and scratch")
            runs.append(run_pair(config, scenario, signal, seed))
    summary = summarize(runs)
    return {
        "notice": (
            "Synthetic PPO correctness cross-check only. SB3 remains the "
            "only source of reported results."
        ),
        "requested_timesteps": TIMESTEPS,
        "actual_timesteps_per_run": trained_timesteps(config),
        "seeds": list(SEEDS),
        "oos_segments_per_seed": OOS_SEGMENTS,
        "agreement_criterion": AGREEMENT_CRITERION,
        "runs": runs,
        "summary": summary,
        "agreement": check_agreement(summary),
        "implementation_matches_sb3": matches_sb3(runs),
    }


def trained_timesteps(config: ExperimentConfig) -> int:
    """Return TIMESTEPS rounded up to whole rollouts, the steps PPO trains.

    PPO only updates on whole rollouts, so 10,000 requested steps train
    10,240 with the prototype's rollout size.
    """
    rollout_size = config.ppo.n_steps * config.ppo.n_envs
    return rollout_size * ((TIMESTEPS + rollout_size - 1) // rollout_size)


def run_pair(
    config: ExperimentConfig, scenario: str, signal: float, seed: int
) -> dict[str, Any]:
    """Train and evaluate SB3 and the scratch PPO on one synthetic market.

    Both learners get the same training data and seed, so any difference
    comes from the implementation, not from the data.
    """
    training, tests = make_segments(seed, signal, OOS_SEGMENTS)
    market, _, features, _ = training
    sb3_model = train_sb3(config, features, market, seed, TIMESTEPS)
    scratch_model = train_scratch(config, features, market, seed)
    return {
        "scenario": scenario,
        "seed": seed,
        "sb3": evaluate_run(sb3_model, config, training, tests),
        "scratch": evaluate_run(scratch_model, config, training, tests),
    }


def train_scratch(
    config: ExperimentConfig,
    features: pd.DataFrame,
    market: pd.DataFrame,
    seed: int,
) -> PPOAgent:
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


def evaluate_run(
    model: ActionPolicy,
    config: ExperimentConfig,
    training: Segment,
    tests: list[Segment],
    evaluate: Evaluation = evaluate_synthetic_policy,
) -> dict[str, Any]:
    """Score a trained model in sample and on the held-out segments.

    Args:
        model: The trained policy.
        config: Experiment config (costs and environment).
        training: The training segment.
        tests: The held-out segments.
        evaluate: Scores one segment; tests substitute a stub.

    Returns:
        Trained steps, the in-sample Sharpe ratio, the defined
        out-of-sample Sharpe ratios, their median, and the in-sample
        Sharpe minus that median (the overfitting measure for pure noise).
        The median and gap are None when undefined.
    """
    market, _, features, _ = training
    in_sample = evaluate(model, config, features, market)["sharpe"]
    test_sharpes = [
        evaluate(model, config, test_features, test_market)["sharpe"]
        for test_market, _, test_features, _ in tests
    ]
    oos_sharpes = [sharpe for sharpe in test_sharpes if sharpe is not None]
    median_oos = median_or_none(oos_sharpes)
    gap = (
        float(in_sample - median_oos)
        if in_sample is not None and median_oos is not None
        else None
    )
    return {
        "trained_timesteps": model.num_timesteps,
        "in_sample_sharpe": in_sample,
        "oos_sharpes": oos_sharpes,
        "median_oos_sharpe": median_oos,
        "median_train_minus_oos_gap": gap,
    }


def summarize(runs: list[dict[str, Any]]) -> Summary:
    """Take each learner's median over seeds, per scenario.

    Undefined (None) values are left out; a median is None when no seed
    defines one.
    """
    summary: Summary = {}
    for scenario, _ in SCENARIOS:
        scenario_runs = [run for run in runs if run["scenario"] == scenario]
        summary[scenario] = {
            learner: {
                key: median_or_none(run[learner][key] for run in scenario_runs)
                for key in ("median_oos_sharpe", "median_train_minus_oos_gap")
            }
            for learner in LEARNERS
        }
    return summary


def check_agreement(summary: Summary) -> dict[str, bool]:
    """Apply the predeclared agreement criterion to the summary medians.

    Planted signal: both median out-of-sample Sharpe ratios are positive
    and differ by at most SHARPE_TOLERANCE. Pure noise: each is within
    SHARPE_TOLERANCE of zero and the two train-minus-OOS gaps differ by
    at most SHARPE_TOLERANCE. Bounds are inclusive; an undefined value
    (None) fails its scenario.
    """
    signal_sb3, signal_scratch = _learner_values(
        summary["planted_signal"], "median_oos_sharpe"
    )
    signal_agrees = (
        signal_sb3 is not None
        and signal_scratch is not None
        and signal_sb3 > 0
        and signal_scratch > 0
        and abs(signal_sb3 - signal_scratch) <= SHARPE_TOLERANCE
    )

    noise = summary["pure_noise"]
    noise_sb3, noise_scratch = _learner_values(noise, "median_oos_sharpe")
    sb3_gap, scratch_gap = _learner_values(noise, "median_train_minus_oos_gap")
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


def matches_sb3(runs: list[dict[str, Any]]) -> bool:
    """Return whether the scratch PPO's results equal SB3's for every run.

    Exact equality, because the scratch PPO is built to reproduce SB3;
    unlike the agreement criterion, this detects any numerical drift.
    """
    return all(run["sb3"] == run["scratch"] for run in runs)


def _learner_values(
    scenario: dict[str, dict[str, float | None]], key: str
) -> tuple[float | None, float | None]:
    """Return (SB3, scratch) values of key for one scenario."""
    return scenario["sb3"][key], scenario["scratch"][key]
