from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from advisor.config import load_config
from advisor.ledger import METRIC_FIELDS
from advisor.training import run as training_run
from tests.test_train_ppo import CONFIG_PATH, _synthetic_training_data

FAKE_COMMIT = "abc123"


def _write_config(path: Path, **overrides: object) -> Path:
    """Write a tiny proto config: one 8-step rollout and two checkpoints."""
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw.update(
        slippage_model="none",
        episode_length=4,
        total_timesteps=8,
        checkpoint_milestones=[4, 8],
    )
    raw["ppo"].update(n_steps=2, batch_size=4, n_epochs=1)
    raw.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the run module's repository root at a scratch directory."""
    data = _synthetic_training_data()
    monkeypatch.setattr(training_run, "ROOT", tmp_path)
    monkeypatch.setattr(training_run, "prepare_fold_data", lambda *_: data)
    monkeypatch.setattr(training_run, "git_revision", lambda _: FAKE_COMMIT)
    monkeypatch.setattr(
        training_run,
        "default_ledger_backup_dir",
        lambda: tmp_path / "ledger-backups",
    )
    return tmp_path


def _ledger_rows(root: Path) -> list[dict[str, str]]:
    with (root / "ledger.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _only_summary(root: Path) -> dict:
    (path,) = (root / "models" / "prototype").glob("summary_*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_run_seeds_writes_one_trial_and_artefact_set_per_seed(
    sandbox: Path,
):
    config_path = _write_config(
        sandbox / "config.yaml",
        window={
            "data_start": "2017-08-17",
            "train_start": "2017-10-16",
            "train_end": "2019-05-17",
            "validation_start": "2019-05-17",
            "validation_end": "2019-08-01",
            "test_start": "2019-08-17",
        },
    )

    summary_path = training_run.run_seeds(config_path, [7, 8])

    assert summary_path.parent == sandbox / "models" / "prototype"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # The notice reports the configured window, not a hard-coded length.
    assert summary["notice"] == (
        "Fold-1 validation is descriptive only (76 days; Sharpe standard "
        "error about 2). Do not rank runs or select checkpoints by it."
    )
    assert [run["seed"] for run in summary["runs"]] == [7, 8]
    assert summary["failures"] == []
    assert set(summary["baselines"]) == {
        "buy_and_hold_btc",
        "equal_weight_btc_eth",
    }
    assert summary["baselines"] == summary["runs"][0]["baselines"]
    assert set(summary["median_iqr"]) == set(METRIC_FIELDS)

    rows = _ledger_rows(sandbox)
    assert [row["seed"] for row in rows] == ["7", "8"]
    assert {row["status"] for row in rows} == {"ok"}
    assert {row["git_commit"] for row in rows} == {FAKE_COMMIT}
    assert [row["run_id"] for row in rows] == [
        run["run_id"] for run in summary["runs"]
    ]
    # The second append snapshotted the first row outside the repository.
    assert len(list((sandbox / "ledger-backups").glob("ledger-*.csv"))) == 1

    for run in summary["runs"]:
        model_dir = sandbox / "models" / "prototype" / run["run_id"]
        assert run["model_dir"] == str(model_dir)
        assert (model_dir / "final_policy.zip").is_file()
        saved = load_config(model_dir / "config.yaml")
        assert saved.seed == run["seed"]
        # The copy next to the model reproduces the hash that was recorded.
        assert saved.config_hash == run["config_hash"]
        assert (sandbox / "runs" / "prototype" / run["run_id"]).is_dir()


def test_failing_seed_is_summarised_then_reported_without_stopping_others(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
):
    healthy = training_run.prepare_fold_data

    def prepare(config, snapshot_dir):
        if config.seed == 8:
            raise ValueError("synthetic failure")
        return healthy(config, snapshot_dir)

    monkeypatch.setattr(training_run, "prepare_fold_data", prepare)
    config_path = _write_config(sandbox / "config.yaml")

    with pytest.raises(RuntimeError, match=r"1 seed\(s\) failed.*summary_"):
        training_run.run_seeds(config_path, [7, 8, 9])

    summary = _only_summary(sandbox)
    assert [run["seed"] for run in summary["runs"]] == [7, 9]
    assert summary["failures"] == [
        {"seed": 8, "error": "ValueError: synthetic failure"}
    ]
    rows = _ledger_rows(sandbox)
    assert [(row["seed"], row["status"]) for row in rows] == [
        ("7", "ok"),
        ("8", "crashed"),
        ("9", "ok"),
    ]


def test_run_seeds_summarises_a_batch_in_which_every_seed_fails(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
):
    def fail(*_args):
        raise ValueError("synthetic failure")

    monkeypatch.setattr(training_run, "prepare_fold_data", fail)
    config_path = _write_config(sandbox / "config.yaml")

    with pytest.raises(RuntimeError, match=r"2 seed\(s\) failed"):
        training_run.run_seeds(config_path, [7, 8])

    summary = _only_summary(sandbox)
    assert summary["runs"] == []
    assert summary["baselines"] == {}
    assert all(
        values == dict.fromkeys(("median", "q25", "q75", "iqr"))
        for values in summary["median_iqr"].values()
    )
    assert [failure["seed"] for failure in summary["failures"]] == [7, 8]


def test_interrupt_stops_the_batch_without_a_summary(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
):
    def interrupt(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(training_run, "prepare_fold_data", interrupt)
    config_path = _write_config(sandbox / "config.yaml")

    with pytest.raises(KeyboardInterrupt):
        training_run.run_seeds(config_path, [7, 8])

    assert not list((sandbox / "models" / "prototype").glob("summary_*"))
    rows = _ledger_rows(sandbox)
    assert [(row["seed"], row["status"]) for row in rows] == [("7", "aborted")]
    assert rows[0]["error"] == "Interrupted by user"


def test_run_seeds_needs_a_git_revision_before_any_seed_starts(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
):
    def not_a_repository(_root):
        raise subprocess.CalledProcessError(128, ["git"])

    monkeypatch.setattr(training_run, "git_revision", not_a_repository)

    with pytest.raises(subprocess.CalledProcessError):
        training_run.run_seeds(_write_config(sandbox / "config.yaml"), [7, 8])

    assert not (sandbox / "ledger.csv").exists()
    assert not (sandbox / "models").exists()


@pytest.fixture
def recorded_runs(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[Path, list[int]]]:
    calls: list[tuple[Path, list[int]]] = []
    monkeypatch.setattr(
        training_run,
        "run_seeds",
        lambda path, seeds: calls.append((path, seeds)),
    )
    return calls


def _run_main(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["train_ppo", *args])
    training_run.main()


def test_main_defaults_to_the_config_seed_and_the_next_two(
    sandbox: Path,
    recorded_runs: list[tuple[Path, list[int]]],
    monkeypatch: pytest.MonkeyPatch,
):
    config_path = _write_config(sandbox / "configs" / "small.yaml", seed=7)

    # A relative path is resolved against the repository root.
    _run_main(monkeypatch, "--config", "configs/small.yaml")

    assert recorded_runs == [(config_path, [7, 8, 9])]


def test_main_default_seeds_wrap_around_the_maximum_seed(
    sandbox: Path,
    recorded_runs: list[tuple[Path, list[int]]],
    monkeypatch: pytest.MonkeyPatch,
):
    config_path = _write_config(sandbox / "config.yaml", seed=2**32 - 1)

    _run_main(monkeypatch, "--config", str(config_path))

    assert recorded_runs == [(config_path, [2**32 - 1, 0, 1])]


def test_main_keeps_explicit_seeds_in_order(
    sandbox: Path,
    recorded_runs: list[tuple[Path, list[int]]],
    monkeypatch: pytest.MonkeyPatch,
):
    config_path = _write_config(sandbox / "config.yaml")

    _run_main(
        monkeypatch,
        "--config",
        str(config_path),
        "--seeds",
        "5",
        "3",
        "9",
        "4",
    )

    assert recorded_runs == [(config_path, [5, 3, 9, 4])]


@pytest.mark.parametrize(
    ("seeds", "message"),
    [
        (["1", "2"], "--seeds must contain 3 to 5 values"),
        (["1", "2", "3", "4", "5", "6"], "--seeds must contain 3 to 5 values"),
        (["1", "1", "2"], "--seeds must be unique"),
        (["1", "2", "-1"], "seed must be between 0 and 4294967295"),
        (["1", "2", "4294967296"], "seed must be between 0 and 4294967295"),
    ],
)
def test_main_rejects_invalid_seed_lists(
    sandbox: Path,
    recorded_runs: list[tuple[Path, list[int]]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    seeds: list[str],
    message: str,
):
    config_path = _write_config(sandbox / "config.yaml")

    with pytest.raises(SystemExit) as exit_info:
        _run_main(monkeypatch, "--config", str(config_path), "--seeds", *seeds)

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert recorded_runs == []
