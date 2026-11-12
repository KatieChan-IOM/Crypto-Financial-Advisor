import csv
from pathlib import Path

import pytest

from advisor.ledger.trial import LEDGER_FIELDS, TrialLedger, TrialRecord

HASH = "a" * 64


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
    assert rows[0]["sharpe"] == "0.8"
    assert rows[1]["error"] == "training failed"


def test_ledger_rejects_a_mismatched_existing_header(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    path.write_text("wrong,header\n", encoding="utf-8")
    record = TrialRecord(
        git_commit="abc123",
        config_hash=HASH,
        seed=7,
        reward="differential_sharpe",
        phase="prototype",
        status="ok",
    )

    with pytest.raises(ValueError, match="unexpected trial-ledger header"):
        TrialLedger(path).append(record)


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
