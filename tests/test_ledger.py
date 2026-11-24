import csv
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields, replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from threading import Event, Thread

import pytest
from filelock import FileLock

from advisor.eval import PerformanceMetrics
from advisor.ledger.trial import (
    LEDGER_FIELDS,
    METRIC_FIELDS,
    TrialLedger,
    TrialRecord,
    default_ledger_backup_dir,
    git_revision,
)

HASH = "a" * 64
RECORD_FIELDS = {
    "git_commit": "abc123",
    "config_hash": HASH,
    "seed": 7,
    "reward": "differential_sharpe",
    "phase": "prototype",
    "status": "ok",
}


def test_default_backup_dir_follows_each_platforms_conventions(
    tmp_path: Path,
) -> None:
    windows = default_ledger_backup_dir(
        {"LOCALAPPDATA": str(tmp_path)}, windows=True
    )
    posix = default_ledger_backup_dir(
        {"XDG_DATA_HOME": str(tmp_path)}, windows=False
    )
    posix_default = default_ledger_backup_dir({}, windows=False)

    assert windows == tmp_path / "Crypto-Financial-Advisor" / "ledger-backups"
    assert posix == tmp_path / "crypto-financial-advisor" / "ledger-backups"
    assert posix_default == (
        Path.home()
        / ".local"
        / "share"
        / "crypto-financial-advisor"
        / "ledger-backups"
    )
    with pytest.raises(RuntimeError, match="LOCALAPPDATA"):
        default_ledger_backup_dir({}, windows=True)


def test_importing_the_ledger_does_not_load_the_environment_stack() -> None:
    code = (
        "import sys, advisor.ledger; "
        "print('gymnasium' in sys.modules or 'pandas' in sys.modules)"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "False"


def test_ledger_appends_success_and_crash_rows(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    ledger = TrialLedger(path)

    ledger.append(
        TrialRecord(
            git_commit="abc123",
            config_hash=HASH,
            seed=7,
            reward="differential_sharpe",
            phase="prototype",
            status="ok",
            fold=1,
            split="validation",
            fee_rate=0.001,
            slippage_model="corwin_schultz",
            timesteps=50_000,
            checkpoint=25_000,
            sharpe=0.8,
        )
    )
    ledger.append(
        TrialRecord(
            git_commit="abc123",
            config_hash=HASH,
            seed=8,
            reward="differential_sharpe",
            phase="prototype",
            status="crashed",
            error="training failed",
        )
    )

    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)

    assert tuple(reader.fieldnames or ()) == LEDGER_FIELDS
    assert [row["status"] for row in rows] == ["ok", "crashed"]
    assert rows[0]["fold"] == "1"
    assert rows[0]["split"] == "validation"
    assert rows[0]["fee_rate"] == "0.001"
    assert rows[0]["slippage_model"] == "corwin_schultz"
    assert rows[0]["timesteps"] == "50000"
    assert rows[0]["checkpoint"] == "25000"
    assert rows[0]["sharpe"] == "0.8"
    assert rows[1]["error"] == "training failed"


def test_ledger_rejects_a_mismatched_existing_header(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    backup_dir = tmp_path / "backups"
    path.write_text("wrong,header\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected trial-ledger header"):
        TrialLedger(path, backup_dir=backup_dir).append(_record())

    assert path.read_text(encoding="utf-8") == "wrong,header\n"
    assert not backup_dir.exists()


def test_ledger_backs_up_prior_rows_before_append(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    backup_dir = tmp_path / "external-backups"
    ledger = TrialLedger(path, backup_dir=backup_dir)
    ledger.append(_record(seed=7))
    assert not backup_dir.exists()
    previous_contents = path.read_bytes()

    ledger.append(_record(seed=8))

    backups = list(backup_dir.iterdir())
    assert len(backups) == 1
    assert backups[0].name.startswith("ledger-")
    assert backups[0].suffix == ".csv"
    assert backups[0].read_bytes() == previous_contents
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["seed"] for row in rows] == ["7", "8"]


def test_failed_backup_blocks_the_append(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    TrialLedger(path).append(_record(seed=7))
    unusable_backup_dir = tmp_path / "backups"
    unusable_backup_dir.write_text("a file, not a directory", encoding="utf-8")
    before = path.read_bytes()

    with pytest.raises(OSError):
        TrialLedger(path, backup_dir=unusable_backup_dir).append(
            _record(seed=8)
        )

    assert path.read_bytes() == before


def test_crashed_trial_requires_an_error_description() -> None:
    with pytest.raises(ValueError, match="must include an error"):
        TrialRecord(
            git_commit="abc123",
            config_hash=HASH,
            seed=7,
            reward="differential_sharpe",
            phase="prototype",
            status="crashed",
        )


def test_run_id_exists_before_the_record_is_written() -> None:
    record = _record()

    assert record.run_id
    assert re.fullmatch(r"[0-9a-f]{32}", record.run_id)
    assert record.to_row()["run_id"] == record.run_id


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("git_commit", "  ", "git_commit must not be empty"),
        ("run_id", "", "run_id must not be empty"),
        ("config_hash", "A" * 64, "lowercase SHA-256"),
        ("config_hash", "a" * 63, "lowercase SHA-256"),
        ("seed", -1, "seed must be between"),
        ("seed", True, "seed must be between"),
        ("status", "unknown", "unsupported trial status"),
        ("fold", 0, "fold must be a positive integer"),
        ("fold", True, "fold must be a positive integer"),
        ("split", "train", "unsupported trial split"),
        ("fee_rate", 1.0, "fee_rate must be finite"),
        ("fee_rate", float("nan"), "fee_rate must be finite"),
        ("fee_rate", True, "fee_rate must be finite"),
        ("slippage_model", "other", "unsupported slippage model"),
        ("timesteps", 0, "timesteps must be a positive integer"),
        ("timesteps", True, "timesteps must be a positive integer"),
        ("checkpoint", 0, "checkpoint must be a positive integer"),
        ("sharpe", float("nan"), "sharpe must be finite"),
        ("max_drawdown", float("-inf"), "max_drawdown must be finite"),
        ("turnover", True, "turnover must be finite"),
        (
            "timestamp_utc",
            datetime(2026, 1, 1),
            "timestamp_utc must include a timezone",
        ),
    ],
)
def test_ledger_metadata_is_validated(
    field: str, value: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        TrialRecord(**{**RECORD_FIELDS, field: value})


def test_every_metric_is_a_record_field_and_a_ledger_column() -> None:
    metrics = PerformanceMetrics(
        annualized_return=0.1,
        sharpe=0.2,
        sortino=0.3,
        max_drawdown=-0.4,
        turnover=5.0,
        total_costs=0.06,
        time_in_market=0.7,
    )
    record_fields = {field.name for field in fields(TrialRecord)}

    row = TrialRecord(**RECORD_FIELDS, **asdict(metrics)).to_row()

    assert set(METRIC_FIELDS) <= record_fields
    assert set(METRIC_FIELDS) <= set(LEDGER_FIELDS)
    assert set(row) == set(LEDGER_FIELDS)
    assert {name: row[name] for name in METRIC_FIELDS} == asdict(metrics)


def test_row_timestamp_is_converted_to_utc() -> None:
    plus_eight = timezone(timedelta(hours=8))
    record = replace(
        _record(),
        timestamp_utc=datetime(2026, 1, 2, 3, 4, 5, tzinfo=plus_eight),
    )

    assert record.to_row()["timestamp_utc"] == "2026-01-01T19:04:05+00:00"


def test_row_timestamp_defaults_to_the_current_utc_time() -> None:
    before = datetime.now(UTC)

    stamp = datetime.fromisoformat(str(_record().to_row()["timestamp_utc"]))

    assert stamp.utcoffset() == timedelta(0)
    assert before <= stamp <= datetime.now(UTC)


def _record(seed: int = 7) -> TrialRecord:
    return TrialRecord(**{**RECORD_FIELDS, "seed": seed})


def test_append_waits_for_the_ledger_lock(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    done = Event()

    def append() -> None:
        TrialLedger(path).append(_record())
        done.set()

    with FileLock(tmp_path / ".ledger.csv.lock"):
        worker = Thread(target=append)
        worker.start()
        assert not done.wait(0.5)
    worker.join(timeout=10)

    assert done.is_set()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_parallel_appends_keep_one_header_and_every_row(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ledger.csv"

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(lambda s: TrialLedger(path).append(_record(s)), range(40))
        )

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert sorted(int(row["seed"]) for row in rows) == list(range(40))
    assert path.read_text(encoding="utf-8").count("run_id") == 1


def test_git_revision_flags_uncommitted_changes(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init")
    (tmp_path / "a.txt").write_text("1", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "init")

    clean = git_revision(tmp_path)
    (tmp_path / "a.txt").write_text("2", encoding="utf-8")
    dirty = git_revision(tmp_path)

    assert re.fullmatch(r"[0-9a-f]{40}", clean)
    assert dirty == f"{clean}+dirty"


def test_git_revision_fails_outside_a_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Keep git from finding a repository in a parent of the temporary folder.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    with pytest.raises(subprocess.CalledProcessError):
        git_revision(tmp_path)
