"""Run configured PPO experiments and write their artefacts and ledger rows."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import pandas as pd
import torch
import yaml
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor._validation import validate_seed
from advisor.baselines import buy_and_hold_btc, monthly_equal_weight
from advisor.config import ExperimentConfig, load_config
from advisor.env import CryptoAllocEnv
from advisor.eval import PerformanceMetrics, calculate_metrics
from advisor.eval.rollout import evaluate_policy
from advisor.ledger.trial import (
    TrialLedger,
    TrialRecord,
    TrialStatus,
    default_ledger_backup_dir,
    git_revision,
)
from advisor.reproducibility import seed_everything
from advisor.training.callback import PPOTrainingCallback
from advisor.training.fold import TrainingData, prepare_fold_data
from advisor.training.model import build_ppo
from advisor.training.summary import (
    RunResult,
    print_summary,
    summarize_runs,
)

ROOT = Path(__file__).resolve().parents[3]
VALIDATION_FREQUENCY = 5_000
DEFAULT_SEED_COUNT = 3


class _RunProgress:
    """What a run has achieved so far, for its ledger row if it stops early."""

    def __init__(self) -> None:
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
) -> Iterator[tuple[DummyVecEnv, CryptoAllocEnv]]:
    with ExitStack() as stack:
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
        validation_env = CryptoAllocEnv.from_config(
            config,
            data.validation_features,
            data.validation_market,
            episode_length=len(data.validation_features) - 1,
            random_start=False,
        )
        stack.callback(validation_env.close)
        yield training_env, validation_env


def evaluate_baselines(
    config: ExperimentConfig, data: TrainingData
) -> dict[str, PerformanceMetrics]:
    """Evaluate baselines on the policy's exact validation dates."""
    dates = pd.DatetimeIndex(data.validation_features.index)
    results = {
        "buy_and_hold_btc": buy_and_hold_btc(
            data.validation_market,
            dates,
            fee_rate=config.fee_rate,
            slippage_model=config.slippage_model,
            slippage_bps=config.slippage_bps,
            slippage_window=config.slippage_window,
        ),
        "equal_weight_btc_eth": monthly_equal_weight(
            data.validation_market,
            dates,
            fee_rate=config.fee_rate,
            slippage_model=config.slippage_model,
            slippage_bps=config.slippage_bps,
            slippage_window=config.slippage_window,
        ),
    }
    return {
        name: calculate_metrics(
            frame["portfolio_return"].to_numpy(dtype=float),
            frame["turnover"].to_numpy(dtype=float),
            frame["total_costs"].to_numpy(dtype=float),
            frame[["btc_weight", "eth_weight"]].to_numpy(dtype=float),
        )
        for name, frame in results.items()
    }


def _run_diagnostics(
    training: dict[str, object],
    policy: PerformanceMetrics,
    baselines: dict[str, PerformanceMetrics],
    validation_days: int,
) -> dict[str, object]:
    policy_turnover_per_day = policy.turnover / validation_days
    equal_weight_turnover_per_day = (
        baselines["equal_weight_btc_eth"].turnover / validation_days
    )
    return {
        **training,
        "validation_turnover_per_day": policy_turnover_per_day,
        "equal_weight_turnover_per_day": equal_weight_turnover_per_day,
        "validation_turnover_vs_equal_weight": (
            policy_turnover_per_day / equal_weight_turnover_per_day
            if equal_weight_turnover_per_day > 0
            else None
        ),
    }


def _save_config(
    config_path: Path, config: ExperimentConfig, destination: Path
) -> None:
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
    model_dir = artifact_root / "models" / "prototype" / run_id
    tensorboard_dir = artifact_root / "runs" / "prototype" / run_id
    checkpoint_dir = model_dir / "checkpoints"
    data = prepare_fold_data(config, artifact_root / "data" / "snapshots")
    model_dir.mkdir(parents=True)
    tensorboard_dir.mkdir(parents=True)
    _save_config(config_path, config, model_dir / "config.yaml")
    data.scaler.save(model_dir / "scaler.json")

    with _build_environments(config, data) as (
        training_env,
        validation_env,
    ):
        callback = PPOTrainingCallback(
            validation_env,
            checkpoint_dir,
            validation_frequency=VALIDATION_FREQUENCY,
            checkpoint_milestones=config.checkpoint_milestones,
            n_envs=config.ppo.n_envs,
            n_steps=config.ppo.n_steps,
        )
        progress.callback = callback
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
        policy_metrics = evaluate_policy(model, validation_env)
        baseline_metrics = evaluate_baselines(config, data)
        validation_days = len(data.validation_features) - 1
        diagnostics = _run_diagnostics(
            callback.diagnostics(),
            policy_metrics,
            baseline_metrics,
            validation_days,
        )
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
    base_config = load_config(config_path)
    git_commit = git_revision(ROOT)
    ledger = TrialLedger(
        ROOT / "ledger.csv", backup_dir=default_ledger_backup_dir()
    )
    results: list[RunResult] = []
    failures: list[dict[str, str | int]] = []
    for seed in seeds:
        config = replace(base_config, seed=seed)
        try:
            result = run_seed(config, config_path, git_commit, ledger)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="experiment YAML, for example configs/proto.yaml",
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
