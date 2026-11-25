"""Tests for advisor.training.bundle and scripts/export_fold1.py.

_make_batch builds, under a scratch root laid out like the repository, what a
finished batch leaves behind: a summary, a ledger (with an older dirty trial
that is not in the batch), per-run model directories and the frozen snapshot.
The refusal cases each break one thing in it.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from advisor.ledger import LEDGER_FIELDS
from advisor.training.bundle import (
    POLICY_FILE,
    RUN_FILES,
    BundleError,
    export_bundle,
)
from advisor.training.daily import DAILY_FILE
from scripts import export_fold1

COMMIT = "a" * 40
EXPERIMENT = "e" * 64
SNAPSHOT = "snapshot.parquet"
SEEDS = (7, 8)


def _run_id(seed: int) -> str:
    return f"{seed:032x}"


def _ledger_row(run_id: str, commit: str, config_hash: str) -> dict[str, str]:
    return {
        "run_id": run_id,
        "git_commit": commit,
        "config_hash": config_hash,
        "status": "ok",
    }


def _write_ledger(root: Path, rows: list[dict[str, str]]) -> None:
    with (root / "ledger.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=LEDGER_FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)


def _read_ledger(root: Path) -> list[dict[str, str]]:
    with (root / "ledger.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _models(root: Path) -> Path:
    return root / "models" / "prototype"


def _summary_path(root: Path) -> Path:
    return _models(root) / "summary_x.json"


def _load_summary(root: Path) -> dict:
    return json.loads(_summary_path(root).read_text(encoding="utf-8"))


def _save_summary(root: Path, summary: dict) -> None:
    _summary_path(root).write_text(json.dumps(summary), encoding="utf-8")


def _make_batch(root: Path) -> Path:
    """Write a finished two-seed batch under root; return its summary path."""
    (root / "data" / "snapshots").mkdir(parents=True)
    (root / "data" / "snapshots" / SNAPSHOT).write_bytes(b"parquet bytes")
    rows = [_ledger_row("older-run", "9" * 40 + "+dirty", "0" * 64)]
    runs = []
    for seed in SEEDS:
        run_id = _run_id(seed)
        run = {
            "run_id": run_id,
            "seed": seed,
            "config_hash": f"{seed:064x}",
            "experiment_hash": EXPERIMENT,
            "policy": {"sharpe": 0.5},
        }
        runs.append(run)
        run_dir = _models(root) / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "metrics.json").write_text(json.dumps(run), "utf-8")
        (run_dir / DAILY_FILE).write_text("date,strategy\n", "utf-8")
        (run_dir / "config.yaml").write_text(
            f"seed: {seed}\nsnapshot_file: {SNAPSHOT}\n", "utf-8"
        )
        (run_dir / "scaler.json").write_text("{}\n", "utf-8")
        (run_dir / POLICY_FILE).write_bytes(b"weights" + bytes([seed]))
        rows.append(_ledger_row(run_id, COMMIT, run["config_hash"]))
    _write_ledger(root, rows)
    summary = {"notice": "Descriptive only.", "runs": runs, "failures": []}
    _save_summary(root, summary)
    return _summary_path(root)


def _export(
    root: Path,
    *,
    lock_path: Path | None = None,
    allow_dirty: bool = False,
) -> Path:
    return export_bundle(
        _summary_path(root),
        ledger_path=root / "ledger.csv",
        models_root=_models(root),
        snapshot_dir=root / "data" / "snapshots",
        output_dir=root / "bundle",
        lock_path=lock_path,
        allow_dirty=allow_dirty,
        created_at=datetime(2026, 11, 25, 12, 0, tzinfo=UTC),
    )


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()


def test_export_copies_the_evidence_and_records_where_it_came_from(
    tmp_path: Path,
):
    """The bundle holds the evidence files, hashes and the commit.

    The ledger copy keeps every row (older trials count too), the weights
    are hashed but not copied, and a hash matches the file's contents with
    line endings read as LF so another platform's checkout verifies.
    """
    _make_batch(tmp_path)
    lock = tmp_path / "requirements-lock.txt"
    lock.write_text("numpy==1.0\n", encoding="utf-8")

    manifest_path = _export(tmp_path, lock_path=lock)

    bundle = tmp_path / "bundle"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_path == bundle / "manifest.json"
    assert manifest["created_utc"] == "2026-11-25T12:00:00+00:00"
    assert manifest["git_commit"] == COMMIT
    assert manifest["clean_commit"] is True
    assert manifest["experiment_hash"] == EXPERIMENT
    assert manifest["seeds"] == [7, 8]
    assert manifest["notice"] == "Descriptive only."
    # The older dirty trial is in the ledger copy and the trial count.
    assert manifest["ledger_trials_total"] == 3
    assert manifest["ledger_trials_in_bundle"] == 2
    assert (bundle / "ledger.csv").read_bytes() == (
        tmp_path / "ledger.csv"
    ).read_bytes()
    assert manifest["snapshot"] == {
        "file": SNAPSHOT,
        "sha256": hashlib.sha256(b"parquet bytes").hexdigest(),
    }
    assert manifest["lock_file_sha256"] == _sha256_lf(lock)
    assert manifest["environment"]["python"]
    assert manifest["environment"]["numpy"] != "not installed"

    expected_files = {"summary.json", "ledger.csv"} | {
        f"runs/{_run_id(seed)}/{name}" for seed in SEEDS for name in RUN_FILES
    }
    assert set(manifest["files"]) == expected_files
    for relative, digest in manifest["files"].items():
        assert _sha256_lf(bundle / relative) == digest
    weights = _models(tmp_path) / _run_id(7) / POLICY_FILE
    assert manifest["runs"][0] == {
        "run_id": _run_id(7),
        "seed": 7,
        "config_hash": f"{7:064x}",
        "final_policy_sha256": hashlib.sha256(
            weights.read_bytes()
        ).hexdigest(),
    }
    assert not list(bundle.rglob(POLICY_FILE))


def test_a_missing_package_is_recorded_as_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A package that cannot be found does not stop the export."""
    _make_batch(tmp_path)

    def version(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", version)

    manifest = json.loads(_export(tmp_path).read_text(encoding="utf-8"))

    assert manifest["environment"]["torch"] == "not installed"
    assert manifest["lock_file_sha256"] is None


def test_dirty_runs_are_refused_unless_allowed(tmp_path: Path):
    """Runs from uncommitted code cannot be traced, so export refuses them."""
    _make_batch(tmp_path)
    rows = _read_ledger(tmp_path)
    for row in rows[1:]:
        row["git_commit"] = f"{COMMIT}+dirty"
    _write_ledger(tmp_path, rows)

    with pytest.raises(BundleError, match=r"uncommitted code .*\+dirty"):
        _export(tmp_path)

    assert not (tmp_path / "bundle").exists()
    manifest = json.loads(
        _export(tmp_path, allow_dirty=True).read_text(encoding="utf-8")
    )
    assert manifest["clean_commit"] is False


def test_a_non_empty_output_directory_is_never_overwritten(tmp_path: Path):
    """Committed evidence from an earlier batch is left alone."""
    _make_batch(tmp_path)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "keep.txt").write_text("earlier evidence", encoding="utf-8")

    with pytest.raises(BundleError, match="is not empty"):
        _export(tmp_path)

    assert [path.name for path in bundle.iterdir()] == ["keep.txt"]


def _fail_a_seed(root: Path) -> None:
    summary = _load_summary(root)
    summary["failures"] = [{"seed": 9, "error": "ValueError: boom"}]
    _save_summary(root, summary)


def _empty_the_batch(root: Path) -> None:
    summary = _load_summary(root)
    summary["runs"] = []
    _save_summary(root, summary)


def _drop_a_ledger_row(root: Path) -> None:
    _write_ledger(root, _read_ledger(root)[:2])


def _crash_a_ledger_row(root: Path) -> None:
    rows = _read_ledger(root)
    rows[1]["status"] = "crashed"
    _write_ledger(root, rows)


def _change_a_ledger_hash(root: Path) -> None:
    rows = _read_ledger(root)
    rows[1]["config_hash"] = "f" * 64
    _write_ledger(root, rows)


def _mix_commits(root: Path) -> None:
    rows = _read_ledger(root)
    rows[2]["git_commit"] = "b" * 40
    _write_ledger(root, rows)


def _delete_the_weights(root: Path) -> None:
    (_models(root) / _run_id(8) / POLICY_FILE).unlink()


def _edit_a_metrics_file(root: Path) -> None:
    path = _models(root) / _run_id(7) / "metrics.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["policy"]["sharpe"] = 9.9
    path.write_text(json.dumps(saved), encoding="utf-8")


def _forget_the_experiment_hash(root: Path) -> None:
    # Metrics files are kept equal to the summary so only the hash is wrong.
    summary = _load_summary(root)
    for run in summary["runs"]:
        del run["experiment_hash"]
        path = _models(root) / run["run_id"] / "metrics.json"
        path.write_text(json.dumps(run), encoding="utf-8")
    _save_summary(root, summary)


def _split_the_experiment_hash(root: Path) -> None:
    summary = _load_summary(root)
    summary["runs"][1]["experiment_hash"] = "d" * 64
    path = _models(root) / _run_id(8) / "metrics.json"
    path.write_text(json.dumps(summary["runs"][1]), encoding="utf-8")
    _save_summary(root, summary)


def _use_two_snapshots(root: Path) -> None:
    path = _models(root) / _run_id(8) / "config.yaml"
    path.write_text("seed: 8\nsnapshot_file: other.parquet\n", "utf-8")


def _delete_the_snapshot(root: Path) -> None:
    (root / "data" / "snapshots" / SNAPSHOT).unlink()


@pytest.mark.parametrize(
    ("break_batch", "message"),
    [
        (_fail_a_seed, "1 seed.* failed"),
        (_empty_the_batch, "no completed runs"),
        (_drop_a_ledger_row, "is not in the ledger"),
        (_crash_a_ledger_row, "ledger status crashed"),
        (_change_a_ledger_hash, "different config hash"),
        (_mix_commits, "different commits"),
        (_delete_the_weights, "is missing final_policy.zip"),
        (_edit_a_metrics_file, "differs from the summary"),
        (_forget_the_experiment_hash, "one experiment hash"),
        (_split_the_experiment_hash, "one experiment hash"),
        (_use_two_snapshots, "different snapshots"),
        (_delete_the_snapshot, "snapshot .* is missing"),
    ],
)
def test_an_untraceable_batch_is_refused_before_anything_is_written(
    tmp_path: Path,
    break_batch: Callable[[Path], None],
    message: str,
):
    """Each inconsistency stops the export, with nothing written."""
    _make_batch(tmp_path)
    break_batch(tmp_path)

    with pytest.raises(BundleError, match=message):
        _export(tmp_path)

    assert not (tmp_path / "bundle").exists()


def test_the_script_exports_relative_to_the_repository_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """A relative --summary and the default output resolve under the root."""
    _make_batch(tmp_path)
    monkeypatch.setattr(export_fold1, "ROOT", tmp_path)

    export_fold1.main(["--summary", "models/prototype/summary_x.json"])

    manifest = tmp_path / "reports" / "fold1" / "manifest.json"
    assert manifest.is_file()
    assert str(manifest) in capsys.readouterr().out


def test_the_script_reports_an_untraceable_batch_as_a_usage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """An inconsistent batch exits with status 2 and says why."""
    _make_batch(tmp_path)
    _fail_a_seed(tmp_path)
    monkeypatch.setattr(export_fold1, "ROOT", tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        export_fold1.main(["--summary", str(_summary_path(tmp_path))])

    assert exit_info.value.code == 2
    assert "failed in this batch" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()
