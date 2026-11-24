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

    Each field is the ledger column of the same name. git_commit is the
    commit hash, suffixed +dirty when the tree had uncommitted changes
    (see git_revision), and config_hash is the SHA-256 of the full
    experiment config, seed included. run_id is a 32-character hex UUID,
    generated when omitted, which also names the run's artefact directories.
    timestamp_utc is when the row was written; it must carry a timezone
    and defaults to the time of to_row.

    fold and split say which data the metrics describe (the
    prototype only reports fold 1 validation). fee_rate is a fraction of
    the traded value (0.001 is 10 bp). timesteps is the number of
    environment steps actually trained, which a whole number of rollouts can
    push past the configured total. checkpoint is the requested milestone
    of the last checkpoint saved, not a step count. reward and phase
    are recorded as given.

    status is ok, crashed (an Exception ended the run; an
    error is then required) or aborted (any other exit, such as
    KeyboardInterrupt or SystemExit). The metric fields are those of
    PerformanceMetrics (annualised return and drawdown as fractions;
    turnover and costs summed over the evaluated days). They stay None,
    an empty cell, for a trial that never produced them or whose ratio is
    undefined.

    Raises ValueError for any invalid or non-finite field.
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
        SHA-256 digest, an invalid seed, an unknown status, split or
        slippage model, a crashed trial without an error message,
        non-positive fold, timesteps or checkpoint, a non-finite fee or
        metric, and a timestamp without a timezone. Metrics may be None
        (crashed and aborted runs have none) but never NaN or infinite,
        so the CSV can always be read back as numbers.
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
    """Current commit hash, suffixed +dirty if the tree has changes.

    A trial run from uncommitted code cannot be reproduced from its hash
    alone, so the ledger records that explicitly. Untracked files that are
    not git-ignored count as changes.

    Raises subprocess.CalledProcessError if repo is not a git
    repository or has no commit yet, and FileNotFoundError if git is
    not installed.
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
    """Return a per-user data directory outside the repository.

    Backups live outside the repo so that cleaning or re-cloning it cannot
    delete them. On Windows this is
    %LOCALAPPDATA%/Crypto-Financial-Advisor/ledger-backups (a
    RuntimeError if that variable is unset); elsewhere
    $XDG_DATA_HOME/crypto-financial-advisor/ledger-backups, falling back
    to ~/.local/share.

    environ and windows are parameters so both layouts can be tested
    on any operating system.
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
    """Append rows without replacing prior trial results.

    Appends are serialised with a file lock so parallel seeds cannot
    interleave rows or write the header twice. When backup_dir is set,
    each append first copies the existing ledger there as
    ledger-<UTC timestamp>-<uuid>.csv. Backups are never pruned.

    A failed backup blocks the append: history is not extended without its
    safety copy. The cost is that a broken backup directory stops all
    recording until it is fixed.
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

        Raises ValueError if an existing file has a different header,
        OSError if the backup fails (in both cases nothing is appended)
        and filelock.Timeout if the lock stays held for 30 seconds.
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
