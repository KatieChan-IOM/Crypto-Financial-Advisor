"""Append-only CSV recording for experiment trials."""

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
METRIC_FIELDS = tuple(field.name for field in fields(PerformanceMetrics))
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
    """Current commit hash, suffixed ``+dirty`` if the tree has changes.

    A trial run from uncommitted code cannot be reproduced from its hash
    alone, so the ledger records that explicitly.
    """

    def run(*args: str) -> str:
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

    ``environ`` and ``windows`` are parameters so both layouts can be tested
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
    interleave rows or write the header twice.
    """

    def __init__(
        self,
        path: str | Path = "ledger.csv",
        *,
        backup_dir: str | Path | None = None,
    ) -> None:
        self.path = Path(path)
        self.backup_dir = None if backup_dir is None else Path(backup_dir)

    def _backup_existing(self) -> None:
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
        self.path.parent.mkdir(parents=True, exist_ok=True)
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
                self._backup_existing()
            writer.writerow(record.to_row())
