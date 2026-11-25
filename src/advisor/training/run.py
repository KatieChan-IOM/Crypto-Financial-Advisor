"""Run configured PPO experiments and write their artefacts and ledger rows.

Each seed trains one Stable-Baselines3 PPO model on the fold-1 training
window, scores it on the validation window beside the baselines and appends a
trial to the ledger, including runs that crash or abort. Fold-1 validation is
descriptive only: it must not rank seeds or select checkpoints.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

import pandas as pd
import torch
import yaml
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor._validation import validate_seed
from advisor.baselines import (
    buy_and_hold_btc,
    buy_and_hold_eth,
    hold_cash,
    monthly_equal_weight,
)
from advisor.config import ExperimentConfig, SlippageModel, load_config
from advisor.env import ACTION_COUNT, CryptoAllocEnv
from advisor.eval import (
    PerformanceMetrics,
    action_shares,
    calculate_metrics,
    rollout_metrics,
    rollout_policy,
)
from advisor.ledger.trial import (
    TrialLedger,
    TrialRecord,
    TrialStatus,
    default_ledger_backup_dir,
    git_revision,
)
from advisor.reproducibility import seed_everything
from advisor.training.callback import PPOTrainingCallback
from advisor.training.daily import (
    DAILY_FILE,
    POLICY_STRATEGY,
    build_daily_paths,
    paired_sharpe_tests,
    strategy_statistics,
    write_daily_paths,
)
from advisor.training.fold import TrainingData, prepare_fold_data
from advisor.training.model import build_ppo
from advisor.training.null import (
    matched_switch_probability,
    random_policy_null,
)
from advisor.training.summary import (
    RunResult,
    print_summary,
    summarize_runs,
)

# Repository root, derived from this file's location. That is only correct
# for an editable install of a source checkout (pip install -e .); from a
# regular install parents[3] points into site-packages, so config, data,
# ledger and artefact paths would all be wrong.
ROOT = Path(__file__).resolve().parents[3]
VALIDATION_FREQUENCY = 5_000  # environment steps between validations
DEFAULT_SEED_COUNT = 3


class _RunProgress:
    """What a run has achieved so far, for its ledger row if it stops early.

    trained_timesteps is only set once learn returns, so a run that
    fails inside training records no timesteps, but checkpoint still
    reports the latest checkpoint the callback saved before the failure.
    """

    def __init__(self) -> None:
        """Start with nothing trained and no callback attached yet."""
        self.trained_timesteps = 0
        self.callback: PPOTrainingCallback | None = None
        self.final_checkpoint: int | None = None

    @property
    def checkpoint(self) -> int | None:
        """The final checkpoint, else the latest one saved before stopping."""
        if self.final_checkpoint is not None:
            return self.final_checkpoint
        if self.callback is None or not self.callback.saved_milestones:
            return None
        return max(self.callback.saved_milestones)


@contextmanager
def _build_environments(
    config: ExperimentConfig, data: TrainingData
) -> Iterator[tuple[DummyVecEnv, CryptoAllocEnv, CryptoAllocEnv]]:
    """Yield the training vector, validation and training-check environments.

    A context manager so all are closed however the run ends, including when
    building a later one fails after an earlier one exists. Training episodes
    start at random rows; the validation episode is the whole validation
    slice from its first row (len(features) - 1 steps). The training-check
    environment is the whole training window as one deterministic episode,
    used only to measure how far the final policy has overfitted.
    """
    with ExitStack() as stack:
        # DummyVecEnv steps the environments one after another in this
        # process: the environment is cheap, so worker processes would add
        # overhead and make seeded runs harder to reproduce. Monitor records
        # the episode reward and length that SB3 logs to TensorBoard.
        training_env = DummyVecEnv(
            [
                lambda: Monitor(
                    CryptoAllocEnv.from_config(
                        config,
                        data.training_features,
                        data.training_market,
                        random_start=True,
                    )
                )
                for _ in range(config.ppo.n_envs)
            ]
        )
        stack.callback(training_env.close)
        # The validation episode is deterministic (starts at the first row,
        # random_start=False) and covers the whole slice, so every
        # evaluation scores the same days and values are comparable over time.
        validation_env = CryptoAllocEnv.from_config(
            config,
            data.validation_features,
            data.validation_market,
            episode_length=len(data.validation_features) - 1,
            random_start=False,
        )
        stack.callback(validation_env.close)
        training_check_env = CryptoAllocEnv.from_config(
            config,
            data.training_features,
            data.training_market,
            episode_length=len(data.training_features) - 1,
            random_start=False,
        )
        stack.callback(training_check_env.close)
        yield training_env, validation_env, training_check_env


class _CostSettings(TypedDict):
    """The fee and slippage keyword arguments the references take."""

    fee_rate: float
    slippage_model: SlippageModel
    slippage_bps: float
    slippage_window: int


def baseline_frames(
    config: ExperimentConfig, data: TrainingData
) -> dict[str, pd.DataFrame]:
    """Return the references' daily results on the policy's validation dates.

    The frames are buy_and_hold_btc, equal_weight_btc_eth (monthly
    rebalanced), buy_and_hold_eth and cash, traded with the config's fee and
    slippage model and decided on the same days as the policy, so the
    comparison covers the same returns. The last two are references rather
    than competitors: the coin the policy did not hold, and doing nothing.
    """
    dates = pd.DatetimeIndex(data.validation_features.index)
    settings: _CostSettings = {
        "fee_rate": config.fee_rate,
        "slippage_model": config.slippage_model,
        "slippage_bps": config.slippage_bps,
        "slippage_window": config.slippage_window,
    }
    return {
        "buy_and_hold_btc": buy_and_hold_btc(
            data.validation_market, dates, **settings
        ),
        "equal_weight_btc_eth": monthly_equal_weight(
            data.validation_market, dates, **settings
        ),
        "buy_and_hold_eth": buy_and_hold_eth(
            data.validation_market, dates, **settings
        ),
        "cash": hold_cash(data.validation_market, dates, **settings),
    }


def evaluate_baselines(
    config: ExperimentConfig, data: TrainingData
) -> dict[str, PerformanceMetrics]:
    """Evaluate baselines on the policy's exact validation dates.

    Returns metrics for every reference in baseline_frames, so the
    comparison covers the same returns.
    """
    return {
        name: calculate_metrics(
            frame["portfolio_return"].to_numpy(dtype=float),
            frame["turnover"].to_numpy(dtype=float),
            frame["total_costs"].to_numpy(dtype=float),
            frame[["btc_weight", "eth_weight"]].to_numpy(dtype=float),
        )
        for name, frame in baseline_frames(config, data).items()
    }


def _run_diagnostics(
    training: dict[str, object],
    policy: PerformanceMetrics,
    baselines: dict[str, PerformanceMetrics],
    validation_days: int,
    validation_action_frequencies: list[float],
    training_sharpe: float | None,
) -> dict[str, object]:
    """Add validation turnover and overfitting checks to the training ones.

    Metrics hold turnover summed over the validation days, so dividing by
    validation_days gives the average fraction of equity traded per day.
    The policy-to-equal-weight ratio flags a policy that churns far more than
    a monthly rebalance; it is None if the baseline never trades.
    validation_action_frequencies are the deterministic policy's action
    shares over the validation days.

    train_minus_validation_sharpe is the in-sample Sharpe of the final policy
    minus its validation Sharpe, a measure of overfitting (None if either
    Sharpe is undefined). Only the difference is kept: the in-sample Sharpe
    itself is never reported or used to choose anything.
    """
    policy_turnover_per_day = policy.turnover / validation_days
    equal_weight_turnover_per_day = (
        baselines["equal_weight_btc_eth"].turnover / validation_days
    )
    gap = (
        None
        if training_sharpe is None or policy.sharpe is None
        else training_sharpe - policy.sharpe
    )
    return {
        **training,
        "validation_action_frequencies": validation_action_frequencies,
        "validation_turnover_per_day": policy_turnover_per_day,
        "equal_weight_turnover_per_day": equal_weight_turnover_per_day,
        "validation_turnover_vs_equal_weight": (
            policy_turnover_per_day / equal_weight_turnover_per_day
            if equal_weight_turnover_per_day > 0
            else None
        ),
        "train_minus_validation_sharpe": gap,
    }


def _save_config(
    config_path: Path, config: ExperimentConfig, destination: Path
) -> None:
    """Copy the config YAML to destination with this run's seed.

    The file is re-read rather than dumped from config so every other
    field stays as written; only seed is replaced, which makes the saved
    copy hash to config.config_hash and lets the run be reproduced from
    the model directory alone.
    """
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["seed"] = config.seed
    destination.write_text(
        yaml.safe_dump(raw, sort_keys=False), encoding="utf-8"
    )


def _execute_seed(
    config: ExperimentConfig,
    config_path: Path,
    artifact_root: Path,
    run_id: str,
    progress: _RunProgress,
) -> tuple[RunResult, PerformanceMetrics]:
    """Train one seed and write its model, scaler, config and metrics.

    Artefacts go under models/prototype/<run_id> and TensorBoard events
    under runs/prototype/<run_id> in artifact_root. The snapshot is
    read from artifact_root/data/snapshots. progress is updated as the
    run advances so the caller can still record a partial run. Returns the
    result and the final policy's validation metrics.
    """
    model_dir = artifact_root / "models" / "prototype" / run_id
    tensorboard_dir = artifact_root / "runs" / "prototype" / run_id
    checkpoint_dir = model_dir / "checkpoints"
    data = prepare_fold_data(config, artifact_root / "data" / "snapshots")
    model_dir.mkdir(parents=True)
    tensorboard_dir.mkdir(parents=True)
    _save_config(config_path, config, model_dir / "config.yaml")
    # The scaler is fitted on the training window only; it is saved next to
    # the model because the policy is meaningless without it.
    data.scaler.save(model_dir / "scaler.json")

    with _build_environments(config, data) as (
        training_env,
        validation_env,
        training_check_env,
    ):
        callback = PPOTrainingCallback(
            validation_env,
            checkpoint_dir,
            validation_frequency=VALIDATION_FREQUENCY,
            checkpoint_milestones=config.checkpoint_milestones,
        )
        progress.callback = callback
        # One thread keeps CPU results identical across machines: parallel
        # reductions can change the order of floating-point sums.
        torch.set_num_threads(1)
        seed_everything(config.seed)
        model = build_ppo(
            config,
            training_env,
            seed=config.seed,
            tensorboard_log=tensorboard_dir,
            verbose=1,
        )
        model.learn(total_timesteps=config.total_timesteps, callback=callback)
        progress.trained_timesteps = model.num_timesteps
        validation_rollout = rollout_policy(model, validation_env)
        policy_metrics = rollout_metrics(validation_rollout)
        training_sharpe = rollout_metrics(
            rollout_policy(model, training_check_env)
        ).sharpe
        baseline_metrics = evaluate_baselines(config, data)
        daily_paths = build_daily_paths(
            pd.DatetimeIndex(data.validation_features.index[1:]),
            validation_rollout,
            baseline_frames(config, data),
        )
        write_daily_paths(daily_paths, model_dir / DAILY_FILE)
        statistics = strategy_statistics(daily_paths)
        policy_cumulative_return = statistics[
            POLICY_STRATEGY
        ].cumulative_return
        validation_days = len(data.validation_features) - 1
        diagnostics = _run_diagnostics(
            callback.diagnostics(),
            policy_metrics,
            baseline_metrics,
            validation_days,
            action_shares(validation_rollout.actions, ACTION_COUNT),
            training_sharpe,
        )
        # The checkpoint is the requested milestone of the last one saved, not
        # the trained step count. Only without milestones is the final policy
        # (saved at the trained step) the sole artefact to point at.
        checkpoint = max(
            callback.saved_milestones, default=progress.trained_timesteps
        )
        model.save(model_dir / "final_policy")
        result = RunResult(
            run_id=run_id,
            seed=config.seed,
            config_hash=config.config_hash,
            trained_timesteps=progress.trained_timesteps,
            checkpoint=checkpoint,
            validation_days=validation_days,
            policy=policy_metrics,
            baselines=baseline_metrics,
            diagnostics=diagnostics,
            model_dir=str(model_dir),
            tensorboard_dir=str(tensorboard_dir),
            strategy_statistics=statistics,
            paired_tests=paired_sharpe_tests(daily_paths),
            random_nulls={
                "uniform": random_policy_null(
                    config,
                    data,
                    policy_metrics.sharpe,
                    policy_cumulative_return,
                    switch_probability=1.0,
                ),
                "matched_switching": random_policy_null(
                    config,
                    data,
                    policy_metrics.sharpe,
                    policy_cumulative_return,
                    switch_probability=matched_switch_probability(
                        validation_rollout.actions
                    ),
                ),
            },
        )
        (model_dir / "metrics.json").write_text(
            f"{json.dumps(asdict(result), indent=2, allow_nan=False)}\n",
            encoding="utf-8",
        )
    return result, policy_metrics


def _append_trial(
    ledger: TrialLedger,
    config: ExperimentConfig,
    git_commit: str,
    run_id: str,
    *,
    status: TrialStatus,
    progress: _RunProgress,
    error: str = "",
    metrics: PerformanceMetrics | None = None,
) -> None:
    """Append one ledger row for a run, whatever its outcome.

    Metrics are only known for a completed run, so crashed and aborted rows
    leave them empty. timesteps is empty until training has finished.
    """
    metric_fields = asdict(metrics) if metrics is not None else {}
    ledger.append(
        TrialRecord(
            git_commit=git_commit,
            config_hash=config.config_hash,
            seed=config.seed,
            reward=config.reward,
            phase=config.phase,
            status=status,
            run_id=run_id,
            fold=1,
            split="validation",
            fee_rate=config.fee_rate,
            slippage_model=config.slippage_model,
            timesteps=progress.trained_timesteps or None,
            checkpoint=progress.checkpoint,
            error=error,
            **metric_fields,
        )
    )


def run_seed(
    config: ExperimentConfig,
    config_path: Path,
    git_commit: str,
    ledger: TrialLedger,
    artifact_root: Path = ROOT,
) -> RunResult:
    """Train and evaluate one seed, appending exactly one trial to the ledger.

    config_path is the YAML config came from; a copy with this seed is
    saved beside the model. Artefacts and the snapshot are read and written
    under artifact_root. Every attempt counts towards the deflated-Sharpe
    trial count, so the ledger row is always written: ok on success,
    crashed when an Exception escapes, and aborted for any other
    exit such as KeyboardInterrupt or SystemExit. A crashed or aborted
    row keeps the latest checkpoint saved before the stop. The original
    exception is always re-raised.

    The append, and the ledger backup before it, can itself fail. That error
    then propagates instead of the run's own, which stays attached as its
    __context__. This is deliberate: a trial must never go unrecorded
    silently, even at the cost of hiding the original failure in the summary.
    """
    run_id = uuid4().hex
    progress = _RunProgress()
    # Leaving the run any way other than returning or raising an Exception
    # (for example SystemExit) is an abort, so it must never read as "ok".
    status: TrialStatus = "aborted"
    error = "Run stopped before completing"
    metrics: PerformanceMetrics | None = None
    try:
        result, metrics = _execute_seed(
            config, config_path, artifact_root, run_id, progress
        )
        progress.final_checkpoint = result.checkpoint
        status, error = "ok", ""
    except KeyboardInterrupt as exc:
        error = str(exc) or "Interrupted by user"
        raise
    except Exception as exc:
        status = "crashed"
        error = f"{type(exc).__name__}: {exc}"
        raise
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # Written here, not after the try, so that no way of leaving the run
        # can skip the record.
        _append_trial(
            ledger,
            config,
            git_commit,
            run_id,
            status=status,
            progress=progress,
            error=error,
            metrics=metrics,
        )
    return result


def run_seeds(config_path: Path, seeds: list[int]) -> Path:
    """Run every seed from one config and write a cross-seed summary.

    Returns the path of models/prototype/summary_<uuid>.json under
    ROOT. A seed that raises an Exception is recorded as a failure and
    the remaining seeds still run; once the summary is written a
    RuntimeError reports the failures. KeyboardInterrupt stops at
    once and writes no summary, though finished seeds keep their artefacts
    and ledger rows. The summary is descriptive only: its baselines come from
    the first successful run (they do not depend on the seed).

    The commit and dirty flag are read once, before the first seed, so every
    run of a batch shares them. Raises subprocess.CalledProcessError if
    ROOT is not a git repository with a commit.
    """
    base_config = load_config(config_path)
    git_commit = git_revision(ROOT)
    # ledger.csv is git-ignored on purpose, so each append first snapshots the
    # previous file outside the repository; wiping or re-cloning the repo then
    # cannot lose trial history.
    ledger = TrialLedger(
        ROOT / "ledger.csv", backup_dir=default_ledger_backup_dir()
    )
    results: list[RunResult] = []
    failures: list[dict[str, str | int]] = []
    for seed in seeds:
        config = replace(base_config, seed=seed)
        try:
            result = run_seed(
                config, config_path, git_commit, ledger, artifact_root=ROOT
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            failures.append(
                {"seed": seed, "error": f"{type(exc).__name__}: {exc}"}
            )
            print(f"Seed {seed} failed; see ledger.csv for the crash row.")
        else:
            results.append(result)

    summary_path = (
        ROOT / "models" / "prototype" / f"summary_{uuid4().hex}.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    validation_days = (
        base_config.window.validation_end - base_config.window.validation_start
    ).days
    median_iqr = summarize_runs(results)
    summary = {
        "notice": (
            "Fold-1 validation is descriptive only "
            f"({validation_days} days; "
            "Sharpe standard error about 2). Do not rank runs or select "
            "checkpoints by it."
        ),
        "runs": [asdict(result) for result in results],
        "baselines": (
            {
                name: asdict(metrics)
                for name, metrics in results[0].baselines.items()
            }
            if results
            else {}
        ),
        "median_iqr": median_iqr,
        "failures": failures,
    }
    summary_path.write_text(
        f"{json.dumps(summary, indent=2, allow_nan=False)}\n",
        encoding="utf-8",
    )
    print_summary(results, median_iqr, summary_path)
    if failures:
        raise RuntimeError(
            f"{len(failures)} seed(s) failed; see the ledger and summary "
            f"at {summary_path}"
        )
    return summary_path


def main() -> None:
    """Parse the command line and run the configured seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help=(
            "experiment YAML, for example configs/proto.yaml; a relative "
            "path is resolved against the repository root, not the current "
            "directory"
        ),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="3 to 5 seeds; by default the config seed and the next two",
    )
    args = parser.parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_config(config_path)
    # The modulo keeps the defaults valid when the config seed is the maximum.
    seeds = (
        args.seeds
        if args.seeds is not None
        else [
            (config.seed + offset) % 2**32
            for offset in range(DEFAULT_SEED_COUNT)
        ]
    )
    if not 3 <= len(seeds) <= 5:
        parser.error("--seeds must contain 3 to 5 values")
    if len(set(seeds)) != len(seeds):
        parser.error("--seeds must be unique")
    try:
        for seed in seeds:
            validate_seed(seed)
    except ValueError as exc:
        parser.error(str(exc))
    run_seeds(config_path, seeds)


if __name__ == "__main__":
    main()
