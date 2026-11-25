"""Typed run results and cross-seed summaries."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from advisor.eval import PerformanceMetrics

# Same tuple as advisor.ledger.METRIC_FIELDS; a test keeps them in step.
METRIC_FIELDS = tuple(field.name for field in fields(PerformanceMetrics))


@dataclass(frozen=True)
class StrategyStatistics:
    """Return and uncertainty of one strategy over the validation days.

    cumulative_return is the compounded net return (a fraction, not
    annualised). The Sharpe fields are annualised; the standard error is the
    asymptotic one (Mertens) and the interval the central 95% of a circular
    block bootstrap. All four are None when the returns do not vary, so
    the Sharpe ratio is undefined. Descriptive only: over about 92 days the
    interval is wide enough that no ranking follows from it.
    """

    cumulative_return: float
    sharpe: float | None
    sharpe_standard_error: float | None
    sharpe_ci_low: float | None
    sharpe_ci_high: float | None


@dataclass(frozen=True)
class PairedSharpeTest:
    """Ledoit-Wolf test of the policy's Sharpe ratio against a baseline's.

    difference is the policy's annualised Sharpe minus the baseline's,
    standard_error its annualised standard error and p_value the two-sided
    bootstrap p-value of equal Sharpe ratios. There is no correction for
    testing several baselines or seeds, and with about 92 days a large
    p-value only says the slice cannot tell them apart.
    """

    difference: float
    standard_error: float
    p_value: float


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
    strategy_statistics maps the policy (named ppo) and each baseline to its
    StrategyStatistics, and paired_tests maps each baseline to the policy's
    PairedSharpeTest against it. model_dir and tensorboard_dir are the
    artefact paths.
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
    strategy_statistics: dict[str, StrategyStatistics] = field(
        default_factory=dict
    )
    paired_tests: dict[str, PairedSharpeTest] = field(default_factory=dict)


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
    print_statistics(runs)
    print(f"Run summary: {summary_path}")


def print_statistics(runs: list[RunResult]) -> None:
    """Print each strategy's return and Sharpe interval, then paired tests.

    The policy is listed for every run; the baselines come from the first
    run (they do not depend on the seed). Nothing is printed for runs
    without statistics.
    """
    rows = [
        (f"PPO seed {run.seed}", run.strategy_statistics["ppo"])
        for run in runs
        if "ppo" in run.strategy_statistics
    ]
    if runs:
        rows += [
            (name, values)
            for name, values in runs[0].strategy_statistics.items()
            if name != "ppo"
        ]
    if rows:
        print(
            "Return and annualised Sharpe uncertainty (95% circular block "
            "bootstrap interval; descriptive only):"
        )
    for name, values in rows:
        print(
            f"  {name}: cumulative return="
            f"{format_metric(values.cumulative_return)}; "
            f"Sharpe={format_metric(values.sharpe)}, "
            f"SE={format_metric(values.sharpe_standard_error)}, "
            f"interval=[{format_metric(values.sharpe_ci_low)}, "
            f"{format_metric(values.sharpe_ci_high)}]"
        )
    tests = [
        (run.seed, name, test)
        for run in runs
        for name, test in run.paired_tests.items()
    ]
    if tests:
        print(
            "Ledoit-Wolf tests of equal Sharpe ratios, policy against each "
            "baseline (two-sided; no multiplicity correction; descriptive "
            "only):"
        )
    for seed, name, test in tests:
        print(
            f"  PPO seed {seed} vs {name}: difference="
            f"{format_metric(test.difference)}, "
            f"SE={format_metric(test.standard_error)}, "
            f"p={format_metric(test.p_value)}"
        )


def print_metrics(name: str, metrics: PerformanceMetrics) -> None:
    """Print one table row: name and every metric, right-aligned."""
    values = [
        format_metric(getattr(metrics, field)) for field in METRIC_FIELDS
    ]
    print(" | ".join(f"{value:>20}" for value in (name, *values)))


def format_metric(value: float | None) -> str:
    """Format a metric to four decimals, or n/a when it is undefined."""
    return "n/a" if value is None else f"{value:.4f}"
