"""Learning curves of a batch, saved as a small CSV beside its evidence bundle.

The curves (validation Sharpe every 5,000 steps, reward, entropy, turnover and
so on) are written to TensorBoard while a run trains, and the event files live
under the git-ignored runs folder. A figure built from them could not be
rebuilt from a clone of the repository, so this module reads them once into a
tidy CSV that is committed next to the bundle. The CSV is derived data: a
provenance file beside it records the event files it came from (with their
hashes) and the summary it was checked against.

Two checks tie the curves to the runs they claim to describe. Each run's
curves must end at the number of steps the summary says it trained, and its
final validation Sharpe must equal the recorded one to float32 precision (the
final evaluation writes the same deterministic number to both).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

from advisor.training.bundle import file_digest

CURVE_COLUMNS = ("run_id", "seed", "tag", "step", "value")
# Wall-clock speed depends on the machine and says nothing about learning.
EXCLUDED_TAGS = ("time/fps",)
VALIDATION_SHARPE_TAG = "validation/sharpe"
# TensorBoard stores float32, so a value written from a float64 differs by up
# to about 1e-7 relative.
SHARPE_TOLERANCE = 1e-6
EVENT_PATTERN = "events.out.tfevents.*"


class CurveError(ValueError):
    """The curves cannot be exported or do not match the run."""


def _event_file(tensorboard_dir: Path) -> Path:
    """Return the single event file under a run's TensorBoard folder.

    Stable-Baselines3 writes it one level down (PPO_1). Zero files, or more
    than one, means the folder is not the log of exactly one run.

    Raises:
        CurveError: If the folder does not hold exactly one event file.
    """
    files = sorted(tensorboard_dir.rglob(EVENT_PATTERN))
    if len(files) != 1:
        raise CurveError(
            f"{tensorboard_dir} must hold exactly one event file, "
            f"found {len(files)}"
        )
    return files[0]


def read_run_curves(event_file: Path, run_id: str, seed: int) -> pd.DataFrame:
    """Return every scalar curve of one run as a tidy frame.

    The columns are CURVE_COLUMNS: one row per tag and logged step, sorted by
    tag then step, with the tags in EXCLUDED_TAGS left out. Values are as
    TensorBoard stored them (float32 precision).

    Raises:
        CurveError: If the file holds no scalars.
    """
    accumulator = EventAccumulator(
        str(event_file), size_guidance={"scalars": 0}
    )
    accumulator.Reload()
    rows = [
        (run_id, seed, tag, point.step, point.value)
        for tag in sorted(accumulator.Tags()["scalars"])
        if tag not in EXCLUDED_TAGS
        for point in accumulator.Scalars(tag)
    ]
    if not rows:
        raise CurveError(f"{event_file} holds no scalar curves")
    return pd.DataFrame(rows, columns=list(CURVE_COLUMNS))


def _check_matches_run(
    curves: pd.DataFrame, run: Mapping[str, Any], run_id: str
) -> None:
    """Raise unless the curves end where the summary says the run did.

    The last step of every curve must be the run's trained_timesteps, and the
    final validation Sharpe must equal the recorded policy Sharpe. A run
    whose recorded Sharpe is undefined (None) has nothing to compare.
    """
    last_steps = curves.groupby("tag")["step"].max()
    expected = run["trained_timesteps"]
    # Checkpoint markers are logged at the step that reached a milestone, so
    # they can end before the run does; every other curve ends with it.
    ends = last_steps[~last_steps.index.str.startswith("checkpoints/")]
    if not (ends == expected).all():
        raise CurveError(
            f"run {run_id}: curves end at steps {sorted(set(ends))}, but "
            f"the summary says it trained {expected}"
        )
    recorded = run["policy"]["sharpe"]
    if recorded is None:
        return
    sharpe = curves[curves["tag"] == VALIDATION_SHARPE_TAG]["value"]
    if sharpe.empty or math.isnan(sharpe.iloc[-1]):
        raise CurveError(f"run {run_id}: no final validation Sharpe logged")
    if abs(float(sharpe.iloc[-1]) - recorded) > SHARPE_TOLERANCE:
        raise CurveError(
            f"run {run_id}: final validation Sharpe {sharpe.iloc[-1]} "
            f"differs from the recorded {recorded}"
        )


def export_learning_curves(
    summary_path: Path, runs_root: Path, output_path: Path
) -> Path:
    """Write the curves of every run in a summary to output_path (a CSV).

    summary_path is a summary.json (the one in a bundle, or a
    summary_<uuid>.json from run_seeds) and runs_root the folder holding each
    run's TensorBoard folder, named by run id (runs/prototype). The CSV has
    CURVE_COLUMNS, runs in summary order, LF line endings. Beside it,
    <name>.provenance.json records the summary's hash, each run's event file
    and its hash, the tags, the row count and the CSV's hash. Returns the
    provenance path.

    Raises:
        CurveError: If output_path exists (earlier evidence is never
            overwritten), a run's log is missing, ambiguous or does not match
            the summary, or the summary has no runs.
    """
    provenance_path = output_path.with_name(
        f"{output_path.stem}.provenance.json"
    )
    for path in (output_path, provenance_path):
        if path.exists():
            raise CurveError(f"{path} already exists; it is not overwritten")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = summary["runs"]
    if not runs:
        raise CurveError("the summary has no runs")

    frames = []
    sources = []
    for run in runs:
        run_id = run["run_id"]
        event_file = _event_file(runs_root / run_id)
        curves = read_run_curves(event_file, run_id, run["seed"])
        _check_matches_run(curves, run, run_id)
        frames.append(curves)
        sources.append(
            {
                "run_id": run_id,
                "seed": run["seed"],
                "event_file": event_file.name,
                "event_file_bytes": event_file.stat().st_size,
                "event_file_sha256": file_digest(event_file),
            }
        )
    combined = pd.concat(frames, ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False, lineterminator="\n")
    provenance = {
        "note": (
            "Derived from the TensorBoard event files of these runs, which "
            "are git-ignored; regenerate with "
            "scripts/export_learning_curves.py"
        ),
        "summary_sha256": file_digest(summary_path),
        "sources": sources,
        "excluded_tags": list(EXCLUDED_TAGS),
        "tags": sorted(combined["tag"].unique()),
        "rows": len(combined),
        "csv_sha256": file_digest(output_path),
    }
    provenance_path.write_text(
        f"{json.dumps(provenance, indent=2, allow_nan=False)}\n",
        encoding="utf-8",
    )
    return provenance_path


def read_learning_curves(path: Path) -> pd.DataFrame:
    """Read a CSV written by export_learning_curves with its column types."""
    return pd.read_csv(path, dtype={"run_id": str, "tag": str})


def curve_quantiles(curves: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Return the median and quartiles of one curve across runs, by step.

    The columns are step, median, q25, q75 and n_runs (how many runs have a
    value at that step; undefined values are skipped). This is the median and
    interquartile band the report's learning-curve figure shows, with no run
    singled out.

    Raises:
        CurveError: If the tag is not in the curves.
    """
    chosen = curves[curves["tag"] == tag]
    if chosen.empty:
        raise CurveError(f"no curve named {tag}")
    grouped = chosen.groupby("step")["value"]
    return pd.DataFrame(
        {
            "median": grouped.median(),
            "q25": grouped.quantile(0.25),
            "q75": grouped.quantile(0.75),
            "n_runs": grouped.count(),
        }
    ).reset_index()
