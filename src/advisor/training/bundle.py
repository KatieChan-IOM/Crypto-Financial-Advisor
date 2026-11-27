"""Export one batch of fold-1 runs as a committable evidence bundle.

The model directories, the ledger and the cross-seed summary are git-ignored,
so on their own they are not evidence anyone else can inspect. The bundle
copies what a reader needs to recompute every reported number (the summary,
the full ledger, and per run the metrics, the per-day validation returns, the
config and the scaler) and records what ties the results to the code and data
that produced them: the commit, the experiment hash, the frozen snapshot's
hash, the policy file hashes and the package versions. Model weights are
hashed, not copied.

Export refuses a batch that cannot be traced: one with failed seeds, rows
missing from the ledger, runs from more than one commit, or runs from
uncommitted code (a commit hash with the +dirty suffix) unless that is
allowed explicitly. It also refuses to write into a non-empty directory, so
committed evidence is never overwritten.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path

import yaml

from advisor.training.daily import DAILY_FILE

RUN_FILES = ("metrics.json", DAILY_FILE, "config.yaml", "scaler.json")
POLICY_FILE = "final_policy.zip"
PACKAGES = (
    "gymnasium",
    "numpy",
    "pandas",
    "scipy",
    "stable-baselines3",
    "torch",
)
DIRTY_SUFFIX = "+dirty"
TEXT_SUFFIXES = {".csv", ".json", ".txt", ".yaml"}


class BundleError(ValueError):
    """The batch cannot be exported as traceable evidence."""


def export_bundle(
    summary_path: Path,
    *,
    ledger_path: Path,
    models_root: Path,
    snapshot_dir: Path,
    output_dir: Path,
    lock_path: Path | None = None,
    allow_dirty: bool = False,
    created_at: datetime | None = None,
) -> Path:
    """Copy one batch's evidence into output_dir and return the manifest path.

    Args:
        summary_path: A summary_<uuid>.json written by run_seeds.
        ledger_path: Ledger holding the batch's rows: each an ok row with
            the same config hash, all from one commit.
        models_root: Holds each run's folder, models_root/<run_id>.
        snapshot_dir: Where the config's frozen snapshot lives.

    Raises:
        BundleError: For any inconsistency, before anything is written.
    """
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = summary["runs"]
    _check_batch(summary, runs)
    ledger_rows = _read_ledger(ledger_path)
    commit = _check_ledger(runs, ledger_rows, allow_dirty)
    experiment_hash = _check_runs(runs, models_root)
    snapshot_name = _snapshot_name(runs, models_root)
    snapshot_path = snapshot_dir / snapshot_name
    if not snapshot_path.is_file():
        raise BundleError(f"the snapshot {snapshot_path} is missing")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise BundleError(
            f"{output_dir} is not empty; remove it or choose another "
            "directory so earlier evidence is not overwritten"
        )

    files = _copy_evidence(
        summary_path, ledger_path, models_root, runs, output_dir
    )
    manifest = {
        "notice": summary["notice"],
        "created_utc": (created_at or datetime.now(UTC)).isoformat(),
        "git_commit": commit,
        "clean_commit": not commit.endswith(DIRTY_SUFFIX),
        "experiment_hash": experiment_hash,
        "seeds": [run["seed"] for run in runs],
        "runs": [
            {
                "run_id": run["run_id"],
                "seed": run["seed"],
                "config_hash": run["config_hash"],
                "final_policy_sha256": file_digest(
                    models_root / run["run_id"] / POLICY_FILE
                ),
            }
            for run in runs
        ],
        "ledger_trials_total": len(ledger_rows),
        "ledger_trials_in_bundle": len(runs),
        "snapshot": {
            "file": snapshot_name,
            "sha256": file_digest(snapshot_path),
        },
        "lock_file_sha256": (
            file_digest(lock_path)
            if lock_path is not None and lock_path.is_file()
            else None
        ),
        "environment": _environment(),
        "hash_note": (
            "SHA-256 of each file; line endings in text files are "
            "normalised to LF first, so a checkout on another platform "
            "gives the same hashes."
        ),
        "files": files,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        f"{json.dumps(manifest, indent=2, allow_nan=False)}\n",
        encoding="utf-8",
    )
    return manifest_path


def _copy_evidence(
    summary_path: Path,
    ledger_path: Path,
    models_root: Path,
    runs: list[dict],
    output_dir: Path,
) -> dict[str, str]:
    """Copy the summary, ledger and each run's files into output_dir.

    Returns:
        The SHA-256 of every copied file, keyed by its path in the bundle.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    _copy(summary_path, output_dir, "summary.json", files)
    _copy(ledger_path, output_dir, "ledger.csv", files)
    for run in runs:
        run_id = run["run_id"]
        for name in RUN_FILES:
            _copy(
                models_root / run_id / name,
                output_dir,
                f"runs/{run_id}/{name}",
                files,
            )
    return files


def _check_batch(summary: dict, runs: list[dict]) -> None:
    """Refuse an empty or partly failed batch."""
    if summary["failures"]:
        raise BundleError(
            f"{len(summary['failures'])} seed(s) failed in this batch; a "
            "bundle needs every seed to have completed"
        )
    if not runs:
        raise BundleError("the summary has no completed runs")


def _read_ledger(path: Path) -> list[dict[str, str]]:
    """Read the whole ledger, since every row counts as a trial."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _check_ledger(
    runs: list[dict], rows: list[dict[str, str]], allow_dirty: bool
) -> str:
    """Match each run to an ok ledger row and return their shared commit."""
    by_id = {row["run_id"]: row for row in rows}
    commits = set()
    for run in runs:
        row = by_id.get(run["run_id"])
        if row is None:
            raise BundleError(f"run {run['run_id']} is not in the ledger")
        if row["status"] != "ok":
            raise BundleError(
                f"run {run['run_id']} has ledger status {row['status']}"
            )
        if row["config_hash"] != run["config_hash"]:
            raise BundleError(
                f"run {run['run_id']} has a different config hash in the "
                "ledger and the summary"
            )
        commits.add(row["git_commit"])
    if len(commits) != 1:
        raise BundleError(
            f"the runs come from different commits: {sorted(commits)}"
        )
    (commit,) = commits
    if commit.endswith(DIRTY_SUFFIX) and not allow_dirty:
        raise BundleError(
            f"the runs were made from uncommitted code ({commit}); commit "
            "first and re-run so the ledger names a commit that can be "
            "checked out, or pass --allow-dirty to export it anyway"
        )
    return commit


def _check_runs(runs: list[dict], models_root: Path) -> str:
    """Check the saved files match the summary; return the experiment hash."""
    for run in runs:
        run_dir = models_root / run["run_id"]
        missing = [
            name
            for name in (*RUN_FILES, POLICY_FILE)
            if not (run_dir / name).is_file()
        ]
        if missing:
            raise BundleError(f"{run_dir} is missing {', '.join(missing)}")
        saved = json.loads((run_dir / "metrics.json").read_text("utf-8"))
        if saved != run:
            raise BundleError(
                f"{run_dir / 'metrics.json'} differs from the summary"
            )
    hashes = {run.get("experiment_hash") for run in runs}
    if len(hashes) != 1 or None in hashes:
        raise BundleError(
            "the runs do not share one experiment hash (runs made before "
            "the hash was recorded cannot be bundled)"
        )
    (experiment_hash,) = hashes
    return str(experiment_hash)


def _snapshot_name(runs: list[dict], models_root: Path) -> str:
    """Return the one snapshot file the runs' saved configs name."""
    names = {
        yaml.safe_load(
            (models_root / run["run_id"] / "config.yaml").read_text("utf-8")
        )["snapshot_file"]
        for run in runs
    }
    if len(names) != 1:
        raise BundleError(
            f"the runs used different snapshots: {sorted(names)}"
        )
    (name,) = names
    return str(name)


def _copy(
    source: Path, output_dir: Path, relative: str, files: dict[str, str]
) -> None:
    """Copy source to output_dir/relative and record its hash."""
    destination = output_dir / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    files[relative] = file_digest(destination)


def file_digest(path: Path) -> str:
    """SHA-256 of a file; text files have CRLF read as LF first."""
    content = path.read_bytes()
    if path.suffix in TEXT_SUFFIXES:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def _environment() -> dict[str, str]:
    """The Python and key package versions this export was made with."""
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions
