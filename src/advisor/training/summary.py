"""Typed run results and cross-seed summaries."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from advisor.eval import PerformanceMetrics

# Same tuple as advisor.ledger.METRIC_FIELDS; a test keeps them in step.
METRIC_FIELDS = tuple(field.name for field in fields(PerformanceMetrics))


@dataclass(frozen=True)
class RunResult:
    """Outcome of one successful seed run, as written to metrics.json.

    run_id is the 32-character hex UUID that also names the artefact
    directories and the ledger row. trained_timesteps counts the steps
    actually trained, a whole number of rollouts and so possibly above the
    configured total. checkpoint is the requested milestone of the last
    checkpoint saved (the trained steps if the config has no milestones).
    validation_days is the number of validation steps, one fewer than the
    validation feature rows. policy holds the final policy's validation
    metrics and baselines the baselines' metrics on the same dates; both
    are descriptive only. diagnostics has the keys of
    PPOTrainingCallback.diagnostics plus validation_action_frequencies (the
    deterministic policy's action shares over the validation days),
    validation_turnover_per_day, equal_weight_turnover_per_day (total
    turnover over the validation days, as a fraction of equity per day),
    validation_turnover_vs_equal_weight (their ratio, None if the
    equal-weight baseline never trades) and train_minus_validation_sharpe
    (the overfitting check, None if either Sharpe is undefined).
    model_dir and tensorboard_dir are the artefact paths.
    """

    run_id: str
    seed: int
    config_hash: str
    trained_timesteps: int
    checkpoint: int
    validation_days: int
    policy: PerformanceMetrics
    baselines: dict[str, PerformanceMetrics]
    diagnostics: dict[str, object]
    model_dir: str
    tensorboard_dir: str


def summarize_runs(
    runs: list[RunResult],
) -> dict[str, dict[str, float | None]]:
    """Summarise every policy metric by median and interquartile range.

    Each metric maps to median, q25, q75 and iqr across the
    runs (linear-interpolated percentiles). Runs where the metric is
    undefined (None, such as a Sharpe ratio without variance) are left
    out for that metric; if no run defines it, all four values are None.
    """
    summary: dict[str, dict[str, float | None]] = {}
    for metric in METRIC_FIELDS:
        values = [
            float(value)
            for run in runs
            if (value := getattr(run.policy, metric)) is not None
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


def print_summary(
    runs: list[RunResult],
    summary: dict[str, dict[str, float | None]],
    summary_path: Path,
) -> None:
    """Print the per-run table, baselines, cross-seed summary and diagnostics.

    Baseline rows come from the first run: they depend on the validation
    dates only, not on the seed. Each run's diagnostics must have the
    PPOTrainingCallback.diagnostics keys.
    """
    print(
        "Fold-1 validation only: descriptive, not for ranking or "
        "checkpoint selection (Sharpe SE about 2)."
    )
    headings = ("strategy", *METRIC_FIELDS)
    print(" | ".join(f"{heading:>20}" for heading in headings))
    for run in runs:
        print_metrics(f"PPO seed {run.seed}", run.policy)
    if runs:
        for name, metrics in runs[0].baselines.items():
            print_metrics(name, metrics)
    for name, values in summary.items():
        median = format_metric(values["median"])
        q25 = format_metric(values["q25"])
        q75 = format_metric(values["q75"])
        print(f"PPO {name} median={median}, IQR=[{q25}, {q75}]")
    for run in runs:
        diagnostics = run.diagnostics
        print(
            f"Seed {run.seed} diagnostics: action frequencies="
            f"{diagnostics['action_frequencies']}; "
            f"policy collapse={diagnostics['policy_collapse']}; "
            "training mean turnover/day="
            f"{diagnostics['training_mean_turnover_per_day']}; "
            "training mean cost (bp/day)="
            f"{diagnostics['training_mean_cost_bps_per_day']}; "
            "TensorBoard="
            f"{run.tensorboard_dir}"
        )
        print(
            f"Seed {run.seed} final policy: last-rollout action "
            f"frequencies={diagnostics['final_rollout_action_frequencies']}; "
            f"entropy={diagnostics['final_policy_entropy']}; "
            "validation action frequencies="
            f"{diagnostics['validation_action_frequencies']}; "
            "train minus validation Sharpe (overfitting check only)="
            f"{diagnostics['train_minus_validation_sharpe']}"
        )
    print(f"Run summary: {summary_path}")


def print_metrics(name: str, metrics: PerformanceMetrics) -> None:
    """Print one table row: name and every metric, right-aligned."""
    values = [
        format_metric(getattr(metrics, field)) for field in METRIC_FIELDS
    ]
    print(" | ".join(f"{value:>20}" for value in (name, *values)))


def format_metric(value: float | None) -> str:
    """Format a metric to four decimals, or n/a when it is undefined."""
    return "n/a" if value is None else f"{value:.4f}"
