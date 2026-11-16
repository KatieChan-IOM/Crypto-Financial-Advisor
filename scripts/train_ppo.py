"""Train the fold-1 PPO prototype from a frozen snapshot."""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.baselines import buy_and_hold_btc, monthly_equal_weight
from advisor.config import ExperimentConfig, load_config
from advisor.data import load_configured_snapshot, select_dates
from advisor.env import CryptoAllocEnv
from advisor.eval import PerformanceMetrics, calculate_metrics
from advisor.features import FoldScaler, compute_features
from advisor.ledger.trial import (
    TrialLedger,
    TrialRecord,
    TrialStatus,
    git_revision,
)
from advisor.reproducibility import seed_everything

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT_COUNT = 4
VALIDATION_FREQUENCY = 5_000
CHECKPOINT_MILESTONES = (25_000, 50_000)
ACTION_COUNT = 4
DEFAULT_SEED_COUNT = 3
METRIC_NAMES = (
    "annualized_return",
    "sharpe",
    "sortino",
    "max_drawdown",
    "turnover",
    "total_costs",
    "time_in_market",
)


@dataclass(frozen=True)
class TrainingData:
    training_market: pd.DataFrame
    training_features: pd.DataFrame
    validation_market: pd.DataFrame
    validation_features: pd.DataFrame
    scaler: FoldScaler


@dataclass(frozen=True)
class RunResult:
    run_id: str
    seed: int
    config_hash: str
    trained_timesteps: int
    checkpoint: int
    validation_days: int
    policy: dict[str, float | None]
    baselines: dict[str, dict[str, float | None]]
    diagnostics: dict[str, object]
    model_dir: str
    tensorboard_dir: str


def evaluate_policy(
    model: PPO, env: CryptoAllocEnv
) -> PerformanceMetrics:
    """Evaluate one deterministic episode and calculate its shared metrics."""
    observation, _ = env.reset(seed=0)
    returns: list[float] = []
    turnovers: list[float] = []
    costs: list[float] = []
    weights: list[np.ndarray] = []
    truncated = False
    while not truncated:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, _, truncated, info = env.step(
            int(np.asarray(action).item())
        )
        returns.append(float(info["portfolio_return"]))
        turnovers.append(float(info["turnover"]))
        costs.append(float(info["fee"]) + float(info["slippage"]))
        weights.append(np.asarray(info["weights"], dtype=float))

    return calculate_metrics(
        np.asarray(returns),
        np.asarray(turnovers),
        np.asarray(costs),
        np.asarray(weights),
    )


def evaluate_baselines(
    config: ExperimentConfig, data: TrainingData
) -> dict[str, PerformanceMetrics]:
    """Evaluate both fixed baselines on the policy's exact validation dates."""
    dates = pd.DatetimeIndex(data.validation_features.index)
    shared_costs = {
        "fee_rate": config.fee_rate,
        "slippage_model": config.slippage_model,
        "slippage_bps": config.slippage_bps,
        "slippage_window": config.slippage_window,
    }
    results = {
        "buy_and_hold_btc": buy_and_hold_btc(
            data.validation_market, dates, **shared_costs
        ),
        "equal_weight_btc_eth": monthly_equal_weight(
            data.validation_market, dates, **shared_costs
        ),
    }
    return {
        name: _metrics_from_results(frame)
        for name, frame in results.items()
    }


def _metrics_from_results(frame: pd.DataFrame) -> PerformanceMetrics:
    return calculate_metrics(
        frame["portfolio_return"].to_numpy(dtype=float),
        frame["turnover"].to_numpy(dtype=float),
        frame["total_costs"].to_numpy(dtype=float),
        frame[["btc_weight", "eth_weight"]].to_numpy(dtype=float),
    )


def summarize_runs(
    runs: list[RunResult],
) -> dict[str, dict[str, float | None]]:
    """Summarise every policy metric by median and interquartile range."""
    summary: dict[str, dict[str, float | None]] = {}
    for metric in METRIC_NAMES:
        values = [
            float(value)
            for run in runs
            if (value := run.policy[metric]) is not None
        ]
        if not values:
            summary[metric] = {
                "median": None,
                "q25": None,
                "q75": None,
                "iqr": None,
            }
            continue
        q25, q75 = np.percentile(values, [25, 75])
        summary[metric] = {
            "median": float(statistics.median(values)),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
        }
    return summary


def prepare_fold_data(
    config: ExperimentConfig, snapshot_dir: str | Path
) -> TrainingData:
    """Prepare fold-1 slices, fitting the scaler on training rows only."""
    market = load_configured_snapshot(config, snapshot_dir)
    features = compute_features(market)
    window = config.window

    training_features_raw = select_dates(
        features, window.train_start, window.train_end
    )
    scaler = FoldScaler().fit(training_features_raw)
    training_features = _scaled_frame(scaler, training_features_raw)

    # The preceding close supplies the first validation decision; its fill
    # occurs on validation_start, so no return uses data outside validation.
    validation_decision_start = window.validation_start - timedelta(days=1)
    validation_features_raw = select_dates(
        features, validation_decision_start, window.validation_end
    )
    validation_features = _scaled_frame(scaler, validation_features_raw)

    return TrainingData(
        training_market=select_dates(
            market, window.data_start, window.train_end
        ),
        training_features=training_features,
        validation_market=select_dates(
            market, window.data_start, window.validation_end
        ),
        validation_features=validation_features,
        scaler=scaler,
    )


def _scaled_frame(
    scaler: FoldScaler, features: pd.DataFrame
) -> pd.DataFrame:
    return pd.DataFrame(
        scaler.transform(features),
        index=features.index,
        columns=features.columns,
    )


class PPOTrainingCallback(BaseCallback):
    """Log diagnostics, validation Sharpe and trained rollout checkpoints."""

    def __init__(
        self,
        validation_env: CryptoAllocEnv,
        checkpoint_dir: str | Path,
        *,
        validation_frequency: int,
        checkpoint_milestones: tuple[int, ...],
        n_envs: int,
        n_steps: int,
    ) -> None:
        super().__init__(verbose=0)
        if validation_frequency < 1:
            raise ValueError("validation_frequency must be positive")
        if n_envs < 1 or n_steps < 1:
            raise ValueError("n_envs and n_steps must be positive")
        if any(milestone < 1 for milestone in checkpoint_milestones):
            raise ValueError("checkpoint milestones must be positive")

        self.validation_env = validation_env
        self.checkpoint_dir = Path(checkpoint_dir)
        self.validation_frequency = validation_frequency
        self.checkpoint_milestones = tuple(sorted(checkpoint_milestones))
        self.n_envs = n_envs
        self.rollout_size = n_envs * n_steps
        self.action_counts = np.zeros(ACTION_COUNT, dtype=np.int64)
        self.training_turnover = 0.0
        self.training_cost = 0.0
        self.training_transitions = 0
        self.validation_evaluations: list[
            tuple[int, PerformanceMetrics]
        ] = []
        self._next_validation_timestep = validation_frequency
        self._saved_milestones: set[int] = set()

    def _on_step(self) -> bool:
        actions = np.asarray(
            self.locals["actions"], dtype=np.int64
        ).reshape(-1)
        if (actions < 0).any() or (actions >= ACTION_COUNT).any():
            raise ValueError("PPO produced an action outside the action space")
        self.action_counts += np.bincount(actions, minlength=ACTION_COUNT)
        total_actions = int(self.action_counts.sum())
        for action, count in enumerate(self.action_counts):
            self.logger.record(
                f"actions/frequency_{action}", int(count) / total_actions
            )

        infos = self.locals["infos"]
        for info in infos:
            self.training_turnover += float(info["turnover"])
            self.training_cost += float(info["fee"]) + float(info["slippage"])
            self.training_transitions += 1
        self.logger.record(
            "training/mean_turnover_per_day",
            self.training_turnover / self.training_transitions,
        )
        self.logger.record(
            "training/mean_cost_bps_per_day",
            self.training_cost / self.training_transitions * 10_000,
        )

        while self.num_timesteps >= self._next_validation_timestep:
            self._evaluate_validation()
            self._next_validation_timestep += self.validation_frequency

        # _on_step runs before PPO updates the rollout. Save after the next
        # update so each checkpoint reflects the requested training milestone.
        completed_steps = max(0, self.num_timesteps - self.n_envs)
        trained_steps = completed_steps - completed_steps % self.rollout_size
        self._save_checkpoints(trained_steps)
        return True

    def _on_training_end(self) -> None:
        trained_steps = self.num_timesteps - (
            self.num_timesteps % self.rollout_size
        )
        self._save_checkpoints(trained_steps)
        if (
            not self.validation_evaluations
            or self.validation_evaluations[-1][0] < self.num_timesteps
        ):
            self._evaluate_validation()
            self.logger.dump(self.num_timesteps)

    def _evaluate_validation(self) -> None:
        metrics = evaluate_policy(self.model, self.validation_env)
        self.validation_evaluations.append((self.num_timesteps, metrics))
        self.logger.record("validation/eval_timesteps", self.num_timesteps)
        self.logger.record(
            "validation/sharpe_defined",
            float(metrics.sharpe is not None),
        )
        if metrics.sharpe is not None:
            self.logger.record("validation/sharpe", metrics.sharpe)

    @property
    def saved_milestones(self) -> tuple[int, ...]:
        return tuple(sorted(self._saved_milestones))

    def diagnostics(self) -> dict[str, object]:
        total_actions = int(self.action_counts.sum())
        frequencies = (
            self.action_counts / total_actions
            if total_actions
            else np.zeros(ACTION_COUNT)
        )
        return {
            "action_frequencies": frequencies.tolist(),
            "policy_collapse": bool(frequencies.max() >= 0.99),
            "training_mean_turnover_per_day": (
                self.training_turnover / self.training_transitions
                if self.training_transitions
                else None
            ),
            "training_mean_cost_bps_per_day": (
                self.training_cost / self.training_transitions * 10_000
                if self.training_transitions
                else None
            ),
        }

    def _save_checkpoints(self, trained_steps: int) -> None:
        for milestone in self.checkpoint_milestones:
            if (
                milestone > trained_steps
                or milestone in self._saved_milestones
            ):
                continue
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = self.checkpoint_dir / f"checkpoint_{milestone}"
            self.model.save(checkpoint_path)
            metadata = {
                "requested_timestep": milestone,
                "trained_timesteps": trained_steps,
            }
            checkpoint_path.with_suffix(".json").write_text(
                f"{json.dumps(metadata, indent=2)}\n", encoding="utf-8"
            )
            self.logger.record(
                f"checkpoints/trained_timesteps_{milestone}", trained_steps
            )
            self._saved_milestones.add(milestone)


def run_seed(
    config: ExperimentConfig,
    config_path: Path,
    git_commit: str,
    ledger: TrialLedger,
    artifact_root: Path = ROOT,
) -> RunResult:
    run_id = uuid4().hex
    model_dir = artifact_root / "models" / "prototype" / run_id
    tensorboard_dir = artifact_root / "runs" / "prototype" / run_id
    checkpoint_dir = model_dir / "checkpoints"
    training_env: DummyVecEnv | None = None
    validation_env: CryptoAllocEnv | None = None
    model: PPO | None = None
    callback: PPOTrainingCallback | None = None
    trained_timesteps = 0

    try:
        try:
            data = prepare_fold_data(
                config, artifact_root / "data" / "snapshots"
            )
            model_dir.mkdir(parents=True)
            tensorboard_dir.mkdir(parents=True)
            _save_config(config_path, config, model_dir / "config.yaml")
            data.scaler.save(model_dir / "scaler.json")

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
                    for _ in range(ENVIRONMENT_COUNT)
                ]
            )
            validation_env = CryptoAllocEnv.from_config(
                config,
                data.validation_features,
                data.validation_market,
                episode_length=len(data.validation_features) - 1,
                random_start=False,
            )
            eligible_milestones = tuple(
                milestone
                for milestone in CHECKPOINT_MILESTONES
                if milestone <= config.total_timesteps
            )
            callback = PPOTrainingCallback(
                validation_env,
                checkpoint_dir,
                validation_frequency=VALIDATION_FREQUENCY,
                checkpoint_milestones=eligible_milestones,
                n_envs=ENVIRONMENT_COUNT,
                n_steps=config.ppo.n_steps,
            )

            torch.set_num_threads(1)
            seed_everything(config.seed)
            model = PPO(
                "MlpPolicy",
                training_env,
                policy_kwargs={"net_arch": [64, 64]},
                learning_rate=config.ppo.learning_rate,
                n_steps=config.ppo.n_steps,
                batch_size=config.ppo.batch_size,
                n_epochs=config.ppo.n_epochs,
                gamma=config.ppo.gamma,
                clip_range=config.ppo.clip_range,
                ent_coef=config.ppo.ent_coef,
                seed=config.seed,
                device=config.device,
                tensorboard_log=str(tensorboard_dir),
                verbose=1,
            )
            model.learn(
                total_timesteps=config.total_timesteps, callback=callback
            )
            trained_timesteps = model.num_timesteps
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
                callback.saved_milestones, default=trained_timesteps
            )
            model.save(model_dir / "final_policy")
            result = RunResult(
                run_id=run_id,
                seed=config.seed,
                config_hash=config.config_hash,
                trained_timesteps=trained_timesteps,
                checkpoint=checkpoint,
                validation_days=validation_days,
                policy=asdict(policy_metrics),
                baselines={
                    name: asdict(metrics)
                    for name, metrics in baseline_metrics.items()
                },
                diagnostics=diagnostics,
                model_dir=str(model_dir),
                tensorboard_dir=str(tensorboard_dir),
            )
            (model_dir / "metrics.json").write_text(
                f"{json.dumps(asdict(result), indent=2, allow_nan=False)}\n",
                encoding="utf-8",
            )
        finally:
            if training_env is not None:
                training_env.close()
            if validation_env is not None:
                validation_env.close()
    except KeyboardInterrupt as exc:
        _append_trial(
            ledger,
            config,
            git_commit,
            run_id,
            status="aborted",
            trained_timesteps=trained_timesteps,
            checkpoint=(
                max(callback.saved_milestones)
                if callback is not None and callback.saved_milestones
                else None
            ),
            error=str(exc) or "Interrupted by user",
        )
        raise
    except Exception as exc:
        _append_trial(
            ledger,
            config,
            git_commit,
            run_id,
            status="crashed",
            trained_timesteps=trained_timesteps,
            checkpoint=(
                max(callback.saved_milestones)
                if callback is not None and callback.saved_milestones
                else None
            ),
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    else:
        _append_trial(
            ledger,
            config,
            git_commit,
            run_id,
            status="ok",
            trained_timesteps=trained_timesteps,
            checkpoint=checkpoint,
            metrics=policy_metrics,
        )
        return result


def _save_config(
    config_path: Path, config: ExperimentConfig, destination: Path
) -> None:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["seed"] = config.seed
    destination.write_text(
        yaml.safe_dump(raw, sort_keys=False), encoding="utf-8"
    )


def _append_trial(
    ledger: TrialLedger,
    config: ExperimentConfig,
    git_commit: str,
    run_id: str,
    *,
    status: TrialStatus,
    trained_timesteps: int,
    checkpoint: int | None,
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
            timesteps=trained_timesteps or None,
            checkpoint=checkpoint,
            error=error,
            **metric_fields,
        )
    )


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


def run_seeds(config_path: Path, seeds: list[int]) -> Path:
    base_config = load_config(config_path)
    git_commit = git_revision(ROOT)
    ledger = TrialLedger(ROOT / "ledger.csv")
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
    summary = {
        "notice": (
            "Fold-1 validation is descriptive only (92 days; Sharpe standard "
            "error about 2). Do not rank runs or select checkpoints by it."
        ),
        "runs": [asdict(result) for result in results],
        "baselines": results[0].baselines if results else {},
        "median_iqr": summarize_runs(results),
        "failures": failures,
    }
    summary_path.write_text(
        f"{json.dumps(summary, indent=2, allow_nan=False)}\n",
        encoding="utf-8",
    )
    _print_summary(results, summary["median_iqr"], summary_path)
    if failures:
        raise RuntimeError(
            f"{len(failures)} seed(s) failed; see the ledger and summary "
            f"at {summary_path}"
        )
    return summary_path


def _print_summary(
    runs: list[RunResult],
    summary: dict[str, dict[str, float | None]],
    summary_path: Path,
) -> None:
    print(
        "Fold-1 validation only: descriptive, not for ranking or "
        "checkpoint selection (Sharpe SE about 2)."
    )
    headings = (
        "strategy",
        *METRIC_NAMES,
    )
    print(" | ".join(f"{heading:>20}" for heading in headings))
    for run in runs:
        _print_metrics(f"PPO seed {run.seed}", run.policy)
    if runs:
        for name, metrics in runs[0].baselines.items():
            _print_metrics(name, metrics)
    for name, values in summary.items():
        median = _format_metric(values["median"])
        q25 = _format_metric(values["q25"])
        q75 = _format_metric(values["q75"])
        print(f"PPO {name} median={median}, IQR=[{q25}, {q75}]")
    for run in runs:
        print(
            f"Seed {run.seed} diagnostics: action frequencies="
            f"{run.diagnostics['action_frequencies']}; "
            f"policy collapse={run.diagnostics['policy_collapse']}; "
            "training mean turnover/day="
            f"{run.diagnostics['training_mean_turnover_per_day']}; "
            "training mean cost (bp/day)="
            f"{run.diagnostics['training_mean_cost_bps_per_day']}; "
            "TensorBoard="
            f"{run.tensorboard_dir}"
        )
    print(f"Run summary: {summary_path}")


def _print_metrics(name: str, metrics: dict[str, float | None]) -> None:
    values = [_format_metric(metrics[field]) for field in METRIC_NAMES]
    print(" | ".join(f"{value:>20}" for value in (name, *values)))


def _format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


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
    if any(not 0 <= seed <= 2**32 - 1 for seed in seeds):
        parser.error("seeds must be between 0 and 2**32 - 1")
    run_seeds(config_path, seeds)


if __name__ == "__main__":
    main()
