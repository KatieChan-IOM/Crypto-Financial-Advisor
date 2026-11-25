"""Tests for advisor.training.curves and scripts/export_learning_curves.py.

_make_batch writes what a finished batch leaves behind: a summary.json and,
for each run, a small TensorBoard log under runs/<run_id>/PPO_1 written with
the same SummaryWriter Stable-Baselines3 uses. The refusal cases each break
one thing in it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from torch.utils.tensorboard import SummaryWriter

from advisor.training.bundle import file_digest
from advisor.training.curves import (
    CURVE_COLUMNS,
    CurveError,
    curve_quantiles,
    export_learning_curves,
    read_learning_curves,
    read_run_curves,
)
from scripts import export_learning_curves as export_script

TRAINED = 300
STEPS = (100, 200, 300)


def _run_id(seed: int) -> str:
    return f"{seed:032x}"


def _write_log(
    root: Path, run_id: str, curves: dict[str, list[tuple[int, float]]]
) -> Path:
    """Write scalar curves to root/run_id/PPO_1 and return the event file."""
    folder = root / run_id / "PPO_1"
    writer = SummaryWriter(str(folder))
    for tag, points in curves.items():
        for step, value in points:
            writer.add_scalar(tag, value, step)
    writer.close()
    (event_file,) = folder.glob("events.out.tfevents.*")
    return event_file


def _curves(seed: int, sharpe: float | None) -> dict:
    """Return the curves of one run: a rising reward and the given Sharpe."""
    curves = {
        "rollout/ep_rew_mean": [(s, seed + s / 100) for s in STEPS],
        "train/entropy_loss": [(s, -1.2 + s / 1000) for s in STEPS],
        "time/fps": [(s, 999.0) for s in STEPS],
        "checkpoints/trained_timesteps_200": [(250, 250.0)],
    }
    if sharpe is not None:
        curves["validation/sharpe"] = [(100, 0.1), (200, 0.2), (300, sharpe)]
    return curves


def _make_batch(
    tmp_path: Path, sharpes: tuple[float | None, ...] = (0.5, 0.7, -0.2)
) -> tuple[Path, Path]:
    """Write logs and a summary for one run per sharpe; return their paths."""
    runs_root = tmp_path / "runs"
    runs = []
    for index, sharpe in enumerate(sharpes):
        seed = 7 + index
        _write_log(runs_root, _run_id(seed), _curves(seed, sharpe))
        runs.append(
            {
                "run_id": _run_id(seed),
                "seed": seed,
                "trained_timesteps": TRAINED,
                "policy": {"sharpe": sharpe},
            }
        )
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"runs": runs}), encoding="utf-8")
    return summary, runs_root


def _export(summary: Path, runs_root: Path, name: str = "curves.csv") -> Path:
    return export_learning_curves(summary, runs_root, summary.parent / name)


def test_a_run_is_read_as_a_tidy_frame_without_machine_speed(tmp_path: Path):
    """One row per tag and step, sorted, with the run and seed on every row.

    time/fps depends on the machine and is dropped. Values come back at
    TensorBoard's float32 precision.
    """
    event_file = _write_log(tmp_path, _run_id(7), _curves(7, 0.5))

    frame = read_run_curves(event_file, _run_id(7), 7)

    assert list(frame.columns) == list(CURVE_COLUMNS)
    assert "time/fps" not in set(frame["tag"])
    assert list(frame["tag"].unique()) == sorted(frame["tag"].unique())
    assert set(frame["run_id"]) == {_run_id(7)}
    assert set(frame["seed"]) == {7}
    reward = frame[frame["tag"] == "rollout/ep_rew_mean"]
    assert reward["step"].tolist() == list(STEPS)
    assert reward["value"].tolist() == pytest.approx([8.0, 9.0, 10.0])
    sharpe = frame[frame["tag"] == "validation/sharpe"]["value"]
    assert sharpe.iloc[-1] == pytest.approx(0.5)


def test_a_log_without_scalars_is_refused(tmp_path: Path):
    """A log holding only the excluded machine-speed curve has no curves."""
    event_file = _write_log(
        tmp_path, _run_id(7), {"time/fps": [(1, 1.0), (2, 2.0)]}
    )

    with pytest.raises(CurveError, match="holds no scalar curves"):
        read_run_curves(event_file, _run_id(7), 7)


def test_export_writes_the_csv_and_a_provenance_file_that_ties_it_down(
    tmp_path: Path,
):
    """The CSV holds every run in summary order, and its provenance matches.

    The provenance records the summary's hash, each run's event file and its
    hash, the tags, the row count and the CSV's own hash, so the derived file
    can be checked against its sources. The CSV has LF line endings so its
    hash is the same on every platform.
    """
    summary, runs_root = _make_batch(tmp_path)

    provenance_path = _export(summary, runs_root)

    csv_path = tmp_path / "curves.csv"
    assert provenance_path == tmp_path / "curves.provenance.json"
    assert b"\r\n" not in csv_path.read_bytes()
    curves = read_learning_curves(csv_path)
    assert list(curves.columns) == list(CURVE_COLUMNS)
    assert list(curves["run_id"].unique()) == [_run_id(s) for s in (7, 8, 9)]
    assert curves["run_id"].map(len).eq(32).all()
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance["summary_sha256"] == file_digest(summary)
    assert provenance["csv_sha256"] == file_digest(csv_path)
    assert provenance["rows"] == len(curves)
    assert provenance["tags"] == sorted(curves["tag"].unique())
    assert provenance["excluded_tags"] == ["time/fps"]
    assert [item["seed"] for item in provenance["sources"]] == [7, 8, 9]
    for source in provenance["sources"]:
        (event_file,) = (runs_root / source["run_id"]).rglob("events.*")
        assert source["event_file"] == event_file.name
        assert source["event_file_sha256"] == file_digest(event_file)
        assert source["event_file_bytes"] == event_file.stat().st_size


@pytest.mark.parametrize("existing", ["curves.csv", "curves.provenance.json"])
def test_an_existing_output_is_never_overwritten(tmp_path: Path, existing):
    """Earlier evidence stays: either output already present is an error."""
    summary, runs_root = _make_batch(tmp_path)
    (tmp_path / existing).write_text("earlier evidence", encoding="utf-8")

    with pytest.raises(CurveError, match="already exists"):
        _export(summary, runs_root)

    assert (tmp_path / existing).read_text(encoding="utf-8") == (
        "earlier evidence"
    )


def test_a_missing_or_ambiguous_log_is_refused(tmp_path: Path):
    """A run needs exactly one event file: none, or two, is an error."""
    summary, runs_root = _make_batch(tmp_path)
    (event_file,) = (runs_root / _run_id(8)).rglob("events.*")
    event_file.unlink()

    with pytest.raises(CurveError, match="exactly one event file, found 0"):
        _export(summary, runs_root)

    _write_log(runs_root, _run_id(8), _curves(8, 0.7))
    _write_log(runs_root / _run_id(8), "PPO_2", _curves(8, 0.7))

    with pytest.raises(CurveError, match="exactly one event file, found 2"):
        _export(summary, runs_root, name="again.csv")


def test_an_empty_summary_is_refused(tmp_path: Path):
    """A summary with no runs has nothing to export."""
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"runs": []}), encoding="utf-8")

    with pytest.raises(CurveError, match="no runs"):
        _export(summary, tmp_path / "runs")


def test_curves_must_end_where_the_summary_says_the_run_did(tmp_path: Path):
    """A log that stops at 300 steps cannot describe a 400-step run."""
    summary, runs_root = _make_batch(tmp_path)
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["runs"][1]["trained_timesteps"] = 400
    summary.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(CurveError, match=r"end at steps \[300\].*trained 400"):
        _export(summary, runs_root)

    assert not (tmp_path / "curves.csv").exists()


def test_the_final_validation_sharpe_must_match_the_recorded_one(
    tmp_path: Path,
):
    """The last point of the Sharpe curve is the run's recorded Sharpe.

    A float32 rounding difference is fine; a different number is not, since
    it would mean the log belongs to another run.
    """
    summary, runs_root = _make_batch(tmp_path)
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["runs"][0]["policy"]["sharpe"] = 0.5 + 1e-8
    summary.write_text(json.dumps(data), encoding="utf-8")

    _export(summary, runs_root)

    data["runs"][2]["policy"]["sharpe"] = 0.9
    summary.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CurveError, match="differs from the recorded 0.9"):
        _export(summary, runs_root, name="mismatch.csv")


def test_an_undefined_recorded_sharpe_needs_no_curve_and_a_defined_one_does(
    tmp_path: Path,
):
    """None is not compared; a recorded number with no logged Sharpe fails."""
    summary, runs_root = _make_batch(tmp_path, sharpes=(None,))

    _export(summary, runs_root)

    data = json.loads(summary.read_text(encoding="utf-8"))
    data["runs"][0]["policy"]["sharpe"] = 0.3
    summary.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CurveError, match="no final validation Sharpe"):
        _export(summary, runs_root, name="again.csv")


def test_a_nan_final_sharpe_does_not_match_a_recorded_number(tmp_path: Path):
    """A NaN logged at the end cannot stand for a defined recorded Sharpe."""
    summary, runs_root = _make_batch(tmp_path, sharpes=(float("nan"),))
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["runs"][0]["policy"]["sharpe"] = 0.3
    summary.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(CurveError, match="no final validation Sharpe"):
        _export(summary, runs_root)


def test_quantiles_give_the_median_and_quartiles_across_runs_by_step():
    """The band is the median and the 25th and 75th percentiles per step.

    Three runs with values 1, 2, 6 at step 10 give median 2, q25 1.5 and q75
    4; an undefined value is skipped, so step 20 has only two runs.
    """
    rows = [
        (_run_id(1), 1, "x", 10, 1.0),
        (_run_id(2), 2, "x", 10, 2.0),
        (_run_id(3), 3, "x", 10, 6.0),
        (_run_id(1), 1, "x", 20, 3.0),
        (_run_id(2), 2, "x", 20, 5.0),
        (_run_id(3), 3, "x", 20, float("nan")),
        (_run_id(1), 1, "other", 10, 100.0),
    ]
    frame = pd.DataFrame(rows, columns=list(CURVE_COLUMNS))

    band = curve_quantiles(frame, "x")

    assert list(band.columns) == ["step", "median", "q25", "q75", "n_runs"]
    assert band["step"].tolist() == [10, 20]
    assert band["median"].tolist() == [2.0, 4.0]
    assert band["q25"].tolist() == [1.5, 3.5]
    assert band["q75"].tolist() == [4.0, 4.5]
    assert band["n_runs"].tolist() == [3, 2]
    with pytest.raises(CurveError, match="no curve named y"):
        curve_quantiles(frame, "y")


def test_quantiles_of_exported_curves_agree_with_numpy(tmp_path: Path):
    """The band from a real export equals numpy percentiles of the reward."""
    summary, runs_root = _make_batch(tmp_path)
    _export(summary, runs_root)
    curves = read_learning_curves(tmp_path / "curves.csv")

    band = curve_quantiles(curves, "rollout/ep_rew_mean")

    # The reward at step s of the run with seed k is k + s / 100.
    for row in band.itertuples():
        values = [seed + row.step / 100 for seed in (7, 8, 9)]
        assert row.median == pytest.approx(np.median(values))
        assert row.q25 == pytest.approx(np.percentile(values, 25))
        assert row.q75 == pytest.approx(np.percentile(values, 75))
        assert row.n_runs == 3


def test_the_script_resolves_paths_against_the_repository_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Relative arguments are taken from the repository root."""
    summary, _ = _make_batch(tmp_path)
    monkeypatch.setattr(export_script, "ROOT", tmp_path)

    export_script.main(
        [
            "--summary",
            "summary.json",
            "--output",
            "out/curves.csv",
            "--runs-root",
            "runs",
        ]
    )

    assert (tmp_path / "out" / "curves.csv").is_file()
    assert "curves.provenance.json" in capsys.readouterr().out
    assert summary.is_file()


def test_the_script_reports_a_mismatch_as_a_usage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Logs that do not match the summary exit with status 2 and say why."""
    summary, _ = _make_batch(tmp_path)
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["runs"][0]["trained_timesteps"] = 999
    summary.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(export_script, "ROOT", tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        export_script.main(
            ["--summary", "summary.json", "--output", "curves.csv"]
            + ["--runs-root", "runs"]
        )

    assert exit_info.value.code == 2
    assert "but the summary says it trained 999" in capsys.readouterr().err
    assert not (tmp_path / "curves.csv").exists()
