"""Tests for advisor.training.run: seed batches and the command line.

The batch tests run real, tiny SB3 trainings against synthetic data, with the
module's root, data loader, git revision and backup directory replaced by the
sandbox fixture so nothing is written to the repository. _write_config
builds the small configs they read. The main tests replace run_seeds
with recorded_runs to check argument handling alone.
"""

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
from advisor.training.bundle import export_bundle
from tests.test_train_ppo import CONFIG_PATH, _synthetic_training_data

FAKE_COMMIT = "abc123"


def _write_config(path: Path, **overrides: object) -> Path:
    """Write a tiny proto config and return its path.

    n_steps=2 over the proto's four environments is one 8-step rollout,
    which reaches total_timesteps=8 and both checkpoints (4 and 8).
    Slippage is off because the synthetic market is shorter than the
    slippage window; slippage_window is 5 so the Corwin-Schultz cost
    scenarios every run reports are defined. overrides replace top-level
    keys such as seed.
    """
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw.update(
        slippage_model="none",
        slippage_window=5,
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
    """Run advisor.training.run against a scratch root with synthetic data.

    It replaces the repository root (so the ledger, models and TensorBoard
    runs land in tmp_path), the fold data loader (offline synthetic
    data), the git revision (a fixed commit, no git needed) and the backup
    directory (kept inside tmp_path, not the user's data folder). Returns
    the scratch root.
    """
    data = _synthetic_training_data()
    # Each name is patched on training_run, which imported it, because
    # that is the module that looks it up when a run starts.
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
    """Read ledger.csv under root as one dictionary per row."""
    with (root / "ledger.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _only_summary(root: Path) -> dict:
    """Load the one batch summary under root; fails if there is not one."""
    (path,) = (root / "models" / "prototype").glob("summary_*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_run_seeds_writes_one_trial_and_artefact_set_per_seed(
    sandbox: Path,
):
    """Each seed gets one ledger row, a model directory and a TensorBoard run.

    The batch writes one summary, and its notice, baselines and medians
    describe those runs. The validation window is shortened so the notice
    shows the configured length (76 days), not a hard-coded 92.
    """
    config_path = _write_config(
        sandbox / "config.yaml",
        # The data are synthetic, so this window only feeds the notice.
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
        "buy_and_hold_eth",
        "cash",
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
        assert saved.experiment_hash == run["experiment_hash"]
        assert (sandbox / "runs" / "prototype" / run["run_id"]).is_dir()


def test_a_real_batch_exports_as_an_evidence_bundle(sandbox: Path):
    """What run_seeds writes is what export_bundle needs.

    This guards the contract between the two: a field renamed or a file
    dropped in a run would otherwise only surface when a real batch is
    exported.
    """
    config_path = _write_config(sandbox / "config.yaml")
    summary_path = training_run.run_seeds(config_path, [7, 8])
    snapshots = sandbox / "data" / "snapshots"
    snapshots.mkdir(parents=True)
    snapshot_name = load_config(config_path).snapshot_file
    (snapshots / snapshot_name).write_bytes(b"frozen snapshot")

    manifest_path = export_bundle(
        summary_path,
        ledger_path=sandbox / "ledger.csv",
        models_root=sandbox / "models" / "prototype",
        snapshot_dir=snapshots,
        output_dir=sandbox / "bundle",
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["git_commit"] == FAKE_COMMIT
    assert manifest["experiment_hash"] == (
        load_config(config_path).experiment_hash
    )
    assert manifest["seeds"] == [7, 8]
    assert manifest["snapshot"]["file"] == snapshot_name
    for run in manifest["runs"]:
        run_dir = sandbox / "bundle" / "runs" / run["run_id"]
        assert (run_dir / "validation_daily.csv").is_file()
        assert (run_dir / "metrics.json").is_file()


def test_failing_seed_is_summarised_then_reported_without_stopping_others(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
):
    """One failing seed neither stops the batch nor goes unrecorded.

    Seeds 7 and 9 finish, seed 8 becomes a crashed row and a summary
    failure, and the batch ends with a RuntimeError naming the summary.
    """
    # The sandbox's synthetic loader, captured before it is replaced below.
    healthy = training_run.prepare_fold_data

    def prepare(config, snapshot_dir):
        """Fail for seed 8 only; otherwise load the synthetic data as usual."""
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
    """A batch in which every seed fails still writes an empty summary.

    The summary has no runs, baselines or statistics, and building it from
    nothing must not crash before the failures are reported.
    """

    def fail(*_args):
        """Fail in place of prepare_fold_data for every seed."""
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
    """An interrupt stops the batch at once and writes no summary.

    The interrupted seed is still recorded as aborted, and later seeds
    never start, so no trial goes missing and none is half-run.
    """

    def interrupt(*_args):
        """Raise KeyboardInterrupt, as if the user pressed Ctrl-C."""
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
    """Outside a git repository the batch fails before any seed starts.

    The commit is read once, up front, so nothing is trained, ledgered or
    written without a revision to record.
    """

    def not_a_repository(_root):
        """Fail as git_revision does outside a repository (exit 128)."""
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
    """Replace run_seeds with a recorder of its (config, seeds) calls.

    It lets the main tests check argument handling without training, and
    returns the list the calls are appended to.
    """
    calls: list[tuple[Path, list[int]]] = []
    monkeypatch.setattr(
        training_run,
        "run_seeds",
        lambda path, seeds: calls.append((path, seeds)),
    )
    return calls


def _run_main(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    """Run main() as if train_ppo had been called with args."""
    monkeypatch.setattr(sys, "argv", ["train_ppo", *args])
    training_run.main()


def test_main_defaults_to_the_config_seed_and_the_next_two(
    sandbox: Path,
    recorded_runs: list[tuple[Path, list[int]]],
    monkeypatch: pytest.MonkeyPatch,
):
    """Without --seeds the batch is the config seed and the next two."""
    config_path = _write_config(sandbox / "configs" / "small.yaml", seed=7)

    # A relative path is resolved against the repository root.
    _run_main(monkeypatch, "--config", "configs/small.yaml")

    assert recorded_runs == [(config_path, [7, 8, 9])]


def test_main_default_seeds_wrap_around_the_maximum_seed(
    sandbox: Path,
    recorded_runs: list[tuple[Path, list[int]]],
    monkeypatch: pytest.MonkeyPatch,
):
    """Default seeds wrap past the largest valid seed instead of overflowing.

    From 2**32 - 1 they continue at 0 and 1, which are valid; counting
    on would produce seeds that the range check rejects.
    """
    config_path = _write_config(sandbox / "config.yaml", seed=2**32 - 1)

    _run_main(monkeypatch, "--config", str(config_path))

    assert recorded_runs == [(config_path, [2**32 - 1, 0, 1])]


def test_main_keeps_explicit_seeds_in_order(
    sandbox: Path,
    recorded_runs: list[tuple[Path, list[int]]],
    monkeypatch: pytest.MonkeyPatch,
):
    """Explicit --seeds are passed on unsorted, in the order given."""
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


def test_main_accepts_ten_seeds_for_the_final_run(
    sandbox: Path,
    recorded_runs: list[tuple[Path, list[int]]],
    monkeypatch: pytest.MonkeyPatch,
):
    """The selection rules need at least 10 seeds, so 10 must be allowed."""
    config_path = _write_config(sandbox / "config.yaml")
    seeds = list(range(7, 17))

    _run_main(
        monkeypatch,
        "--config",
        str(config_path),
        "--seeds",
        *[str(seed) for seed in seeds],
    )

    assert recorded_runs == [(config_path, seeds)]


@pytest.mark.parametrize(
    ("seeds", "message"),
    [
        (["1", "2"], "--seeds must contain 3 to 20 values"),
        (
            [str(seed) for seed in range(1, 22)],
            "--seeds must contain 3 to 20 values",
        ),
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
    """An invalid --seeds list exits with a usage error before any run.

    The cases are too few, too many, duplicated and out-of-range seeds with
    the message expected; status 2 is argparse's usage-error code.
    """
    config_path = _write_config(sandbox / "config.yaml")

    with pytest.raises(SystemExit) as exit_info:
        _run_main(monkeypatch, "--config", str(config_path), "--seeds", *seeds)

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert recorded_runs == []
