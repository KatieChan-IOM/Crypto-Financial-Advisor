"""Typed run results and cross-seed summaries."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from advisor.eval import PerformanceMetrics

METRIC_FIELDS = tuple(field.name for field in fields(PerformanceMetrics))


@dataclass(frozen=True)
class RunResult:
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
    """Summarise every policy metric by median and interquartile range."""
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


def print_metrics(name: str, metrics: PerformanceMetrics) -> None:
    values = [
        format_metric(getattr(metrics, field)) for field in METRIC_FIELDS
    ]
    print(" | ".join(f"{value:>20}" for value in (name, *values)))


def format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"
