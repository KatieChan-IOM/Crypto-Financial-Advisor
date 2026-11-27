"""Append-only CSV ledger of experiment trials.

Every prototype trial, crashed and aborted ones included, becomes one row,
because each one counts towards the deflated-Sharpe trial count. The file is
git-ignored on purpose, so before each append the previous contents are
copied outside the repository (see default_ledger_backup_dir).

This package deliberately avoids importing the environment stack (gymnasium,
pandas), so recording a trial does not pay for loading it.
"""

from __future__ import annotations

import csv
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args
from uuid import uuid4

from filelock import FileLock

from advisor._validation import validate_seed
from advisor.config import SLIPPAGE_MODELS, SlippageModel
from advisor.eval import PerformanceMetrics

TrialStatus = Literal["ok", "crashed", "aborted"]
TrialSplit = Literal["validation", "test"]
TRIAL_STATUSES = get_args(TrialStatus)
TRIAL_SPLITS = get_args(TrialSplit)
# The metric columns are exactly the PerformanceMetrics fields.
# TrialRecord declares each one by hand, so a metric added to
# PerformanceMetrics must be added there too; a test enforces this.
METRIC_FIELDS = tuple(field.name for field in fields(PerformanceMetrics))
# Column order of ledger.csv; an existing file with other columns is
# rejected rather than appended to.
LEDGER_FIELDS = (
    "run_id",
    "timestamp_utc",
    "git_commit",
    "config_hash",
    "seed",
    "fold",
    "split",
    "fee_rate",
    "slippage_model",
    "timesteps",
    "checkpoint",
    "reward",
    "phase",
    "status",
    *METRIC_FIELDS,
    "error",
)


@dataclass(frozen=True)
class TrialRecord:
    """One trial, validated on construction and ready to be a ledger row.

    Each field is the ledger column of the same name. Metric fields are
    those of PerformanceMetrics, and stay None (an empty cell) when a trial
    never produced them or a ratio is undefined.

    Attributes:
        git_commit: Commit hash, suffixed +dirty for uncommitted changes.
        config_hash: SHA-256 of the full config, seed included.
        run_id: 32-character hex UUID, generated when omitted; also names
            the run's artefact folders.
        timestamp_utc: When the row was written; timezone-aware, defaulting
            to the time of to_row.
        fold, split: Which data the metrics describe (fold 1 validation in
            the prototype).
        fee_rate: Fraction of traded value (0.001 is 10 bp).
        timesteps: Steps actually trained; whole rollouts can exceed the
            configured total.
        checkpoint: Requested milestone of the last checkpoint saved.
        status: ok, crashed (an Exception ended it; error is required) or
            aborted (any other exit, such as KeyboardInterrupt).

    Raises:
        ValueError: For any invalid or non-finite field.
    """

    git_commit: str
    config_hash: str
    seed: int
    reward: str
    phase: str
    status: TrialStatus
    run_id: str = field(default_factory=lambda: uuid4().hex)
    timestamp_utc: datetime | None = None
    fold: int | None = None
    split: TrialSplit | None = None
    fee_rate: float | None = None
    slippage_model: SlippageModel | None = None
    timesteps: int | None = None
    checkpoint: int | None = None
    annualized_return: float | None = None
    sharpe: float | None = None
    sortino: float | None = None
    max_drawdown: float | None = None
    turnover: float | None = None
    total_costs: float | None = None
    time_in_market: float | None = None
    error: str = ""

    def __post_init__(self) -> None:
        """Raise ValueError if the record could corrupt the ledger.

        Rejects empty identifiers, a config hash that is not a lowercase
        SHA-256, an invalid seed, an unknown status, split or slippage
        model, a crashed trial without an error, a non-positive fold,
        timesteps or checkpoint, a non-finite fee or metric, and a naive
        timestamp. Metrics may be None but never NaN or infinite, so the
        CSV reads back as numbers.
        """
        if not self.git_commit.strip():
            raise ValueError("git_commit must not be empty")
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty")
        if not re.fullmatch(r"[0-9a-f]{64}", self.config_hash):
            raise ValueError(
                "config_hash must be a lowercase SHA-256 hex digest"
            )
        validate_seed(self.seed)
        if self.status not in TRIAL_STATUSES:
            raise ValueError(f"unsupported trial status: {self.status}")
        if self.status == "crashed" and not self.error.strip():
            raise ValueError(
                "crashed trials must include an error description"
            )
        if self.fold is not None and (
            type(self.fold) is not int or self.fold < 1
        ):
            raise ValueError("fold must be a positive integer when provided")
        if self.split is not None and self.split not in TRIAL_SPLITS:
            raise ValueError(f"unsupported trial split: {self.split}")
        if self.fee_rate is not None and (
            isinstance(self.fee_rate, bool)
            or not isinstance(self.fee_rate, (int, float))
            or not math.isfinite(self.fee_rate)
            or not 0 <= self.fee_rate < 1
        ):
            raise ValueError("fee_rate must be finite and in [0, 1)")
        if (
            self.slippage_model is not None
            and self.slippage_model not in SLIPPAGE_MODELS
        ):
            raise ValueError(
                f"unsupported slippage model: {self.slippage_model}"
            )
        for field_name in ("timesteps", "checkpoint"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(
                    f"{field_name} must be a positive integer when provided"
                )
        for field_name in METRIC_FIELDS:
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{field_name} must be finite when provided")
        if self.timestamp_utc is not None and (
            self.timestamp_utc.tzinfo is None
            or self.timestamp_utc.utcoffset() is None
        ):
            raise ValueError("timestamp_utc must include a timezone")

    def to_row(self) -> dict[str, object]:
        """Return the ledger row keyed by LEDGER_FIELDS.

        The timestamp is converted to UTC; if none was given it is the time
        of this call, so call it once per record you write.
        """
        timestamp = self.timestamp_utc or datetime.now(UTC)
        return {
            "run_id": self.run_id,
            "timestamp_utc": timestamp.astimezone(UTC).isoformat(),
            "git_commit": self.git_commit,
            "config_hash": self.config_hash,
            "seed": self.seed,
            "fold": self.fold,
            "split": self.split,
            "fee_rate": self.fee_rate,
            "slippage_model": self.slippage_model,
            "timesteps": self.timesteps,
            "checkpoint": self.checkpoint,
            "reward": self.reward,
            "phase": self.phase,
            "status": self.status,
            **{field: getattr(self, field) for field in METRIC_FIELDS},
            "error": self.error,
        }


def git_revision(repo: str | Path = ".") -> str:
    """Return the current commit hash, suffixed +dirty if the tree has changes.

    Code that is not committed cannot be reproduced from its hash, so the
    ledger records it. Untracked files that are not git-ignored count.

    Raises:
        subprocess.CalledProcessError: If repo is not a git repository with
            a commit.
        FileNotFoundError: If git is not installed.
    """

    def run(*args: str) -> str:
        """Run git -C <repo> <args> and return its stripped output."""
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    commit = run("rev-parse", "HEAD")
    return f"{commit}+dirty" if run("status", "--porcelain") else commit


def default_ledger_backup_dir(
    environ: Mapping[str, str] = os.environ,
    *,
    windows: bool = os.name == "nt",
) -> Path:
    """Return a per-user data folder outside the repository for backups.

    Outside the repo, so cleaning or re-cloning it cannot delete them:
    %LOCALAPPDATA%/Crypto-Financial-Advisor/ledger-backups on Windows,
    otherwise $XDG_DATA_HOME (or ~/.local/share)/crypto-financial-advisor/
    ledger-backups. environ and windows are parameters so both layouts can
    be tested anywhere.

    Raises:
        RuntimeError: On Windows when LOCALAPPDATA is unset.
    """
    if windows:
        local_app_data = environ.get("LOCALAPPDATA")
        if not local_app_data:
            raise RuntimeError("LOCALAPPDATA is required for ledger backups")
        return (
            Path(local_app_data)
            / "Crypto-Financial-Advisor"
            / "ledger-backups"
        )
    data_home = environ.get("XDG_DATA_HOME")
    base = Path(data_home) if data_home else Path.home() / ".local" / "share"
    return base / "crypto-financial-advisor" / "ledger-backups"


class TrialLedger:
    """Append rows without ever replacing earlier trials.

    Appends hold a file lock, so parallel seeds cannot interleave rows or
    write the header twice. With backup_dir set, each append first copies
    the ledger there as ledger-<UTC timestamp>-<uuid>.csv (never pruned).
    A failed backup blocks the append: history is not extended without its
    safety copy, at the cost of stopping all recording until it is fixed.
    """

    def __init__(
        self,
        path: str | Path = "ledger.csv",
        *,
        backup_dir: str | Path | None = None,
    ) -> None:
        """Create a ledger at path, optionally backed up to backup_dir.

        Nothing is created until the first append. Without a
        backup_dir no backups are made.
        """
        self.path = Path(path)
        self.backup_dir = None if backup_dir is None else Path(backup_dir)

    def _backup_existing(self) -> None:
        """Copy the current ledger into backup_dir, if there is one.

        The copy is staged under a temporary name and moved into place, so an
        interrupted backup never leaves a truncated file under a final name.
        """
        if self.backup_dir is None or not self.path.exists():
            return
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        destination = self.backup_dir / f"ledger-{timestamp}-{uuid4().hex}.csv"
        handle, temporary_name = tempfile.mkstemp(
            dir=self.backup_dir, prefix=".ledger.", suffix=".tmp"
        )
        os.close(handle)
        temporary = Path(temporary_name)
        try:
            shutil.copy2(self.path, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def append(self, record: TrialRecord) -> None:
        """Append record, backing up the previous ledger first.

        Raises:
            ValueError: If the existing file has a different header (nothing
                is appended).
            OSError: If the backup fails (nothing is appended).
            filelock.Timeout: If the lock stays held for 30 seconds.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The header check, backup and write all happen under the lock, so
        # the backup is a consistent snapshot and the header is written once.
        lock = FileLock(
            self.path.with_name(f".{self.path.name}.lock"), timeout=30
        )
        with (
            lock,
            self.path.open("a+", newline="", encoding="utf-8") as stream,
        ):
            stream.seek(0, 2)
            is_empty = stream.tell() == 0
            writer = csv.DictWriter(stream, fieldnames=LEDGER_FIELDS)
            if is_empty:
                writer.writeheader()
            else:
                stream.seek(0)
                existing_fields = next(csv.reader(stream), [])
                if tuple(existing_fields) != LEDGER_FIELDS:
                    raise ValueError(
                        f"{self.path} has an unexpected trial-ledger header"
                    )
                stream.seek(0, 2)
                # Before the write, so a failed or partial append can still
                # be recovered from the copy of the previous state.
                self._backup_existing()
            writer.writerow(record.to_row())
