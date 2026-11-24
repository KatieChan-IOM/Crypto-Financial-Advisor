"""TensorBoard diagnostics and rollout-aligned validation/checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import TensorBoardOutputFormat

from advisor.env import ACTION_COUNT, CryptoAllocEnv
from advisor.eval import PerformanceMetrics
from advisor.eval.rollout import evaluate_policy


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
        self.action_counts = np.zeros(ACTION_COUNT, dtype=np.int64)
        self.training_turnover = 0.0
        self.training_cost = 0.0
        self.training_transitions = 0
        self.validation_evaluations: list[tuple[int, PerformanceMetrics]] = []
        self._next_validation_timestep = validation_frequency
        self._saved_milestones: set[int] = set()

    def _on_step(self) -> bool:
        actions = np.asarray(self.locals["actions"], dtype=np.int64).reshape(
            -1
        )
        if (actions < 0).any() or (actions >= ACTION_COUNT).any():
            raise ValueError("PPO produced an action outside the action space")
        self.action_counts += np.bincount(actions, minlength=ACTION_COUNT)
        total_actions = int(self.action_counts.sum())
        for action, count in enumerate(self.action_counts):
            self.logger.record(
                f"actions/frequency_{action}", int(count) / total_actions
            )

        for info in self.locals["infos"]:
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
        return True

    def _on_rollout_start(self) -> None:
        trained_steps = self.num_timesteps
        if trained_steps >= self._next_validation_timestep:
            self._evaluate_validation()
            while self._next_validation_timestep <= trained_steps:
                self._next_validation_timestep += self.validation_frequency
        self._save_checkpoints(trained_steps)

    def _on_training_end(self) -> None:
        trained_steps = self.num_timesteps
        self._save_checkpoints(trained_steps)
        if (
            not self.validation_evaluations
            or self.validation_evaluations[-1][0] < trained_steps
        ):
            self._evaluate_validation()
            self.logger.dump(trained_steps)

    def _evaluate_validation(self) -> None:
        metrics = evaluate_policy(self.model, self.validation_env)
        trained_steps = self.num_timesteps
        self.validation_evaluations.append((trained_steps, metrics))
        values = {
            "validation/eval_timesteps": trained_steps,
            "validation/sharpe_defined": float(metrics.sharpe is not None),
        }
        if metrics.sharpe is not None:
            values["validation/sharpe"] = metrics.sharpe
        self._write_scalars(values, trained_steps)

    def _write_scalars(self, values: dict[str, float], step: int) -> None:
        """Write scalars to TensorBoard at ``step``.

        Values passed to ``logger.record`` are only written when SB3 next
        dumps, after the following rollout, so they would be plotted one
        rollout later than the policy they describe.
        """
        for output in self.logger.output_formats:
            if isinstance(output, TensorBoardOutputFormat):
                output.write(values, dict.fromkeys(values, ()), step)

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
            self._write_scalars(
                {f"checkpoints/trained_timesteps_{milestone}": trained_steps},
                trained_steps,
            )
            self._saved_milestones.add(milestone)
