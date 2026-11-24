from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

from advisor.config import EnvSettings, load_config
from advisor.env import CryptoAllocEnv
from advisor.eval import PerformanceMetrics
from advisor.features import FoldScaler
from advisor.ledger import METRIC_FIELDS as LEDGER_METRIC_FIELDS
from advisor.ledger.trial import TrialLedger
from advisor.training import run as train_ppo
from advisor.training.callback import PPOTrainingCallback
from advisor.training.fold import TrainingData, prepare_fold_data
from advisor.training.run import evaluate_baselines, run_seed
from advisor.training.summary import (
    METRIC_FIELDS,
    RunResult,
    format_metric,
    print_summary,
    summarize_runs,
)
from tests.helpers import daily_index, market_frame, ohlc, zero_features

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "proto.yaml"


def test_fold_slices_preserve_validation_fill_timing():
    config = load_config(CONFIG_PATH)
    data = prepare_fold_data(config, ROOT / "data" / "snapshots")

    assert len(data.training_features) == 578
    assert data.training_features.index[0].date() == config.window.train_start
    assert data.training_features.index[-1].date() == (
        config.window.train_end - pd.Timedelta(days=1)
    )
    assert len(data.validation_features) == 93
    assert data.validation_features.index[0].date() == (
        config.window.validation_start - pd.Timedelta(days=1)
    )
    assert data.validation_features.index[-1].date() == (
        config.window.validation_end - pd.Timedelta(days=1)
    )
    np.testing.assert_allclose(
        data.training_features.mean().to_numpy(), 0, atol=1e-9
    )
    assert data.validation_market["timestamp"].min().date() == (
        config.window.data_start
    )
    assert data.validation_market["timestamp"].max().date() == (
        config.window.validation_end - pd.Timedelta(days=1)
    )
    baselines = evaluate_baselines(config, data)
    assert set(baselines) == {"buy_and_hold_btc", "equal_weight_btc_eth"}
    assert all(metrics.sharpe is not None for metrics in baselines.values())

    validation_env = CryptoAllocEnv.from_config(
        config,
        data.validation_features,
        data.validation_market,
        episode_length=len(data.validation_features) - 1,
        random_start=False,
    )
    validation_env.reset(seed=0)
    _, _, _, _, first_validation_step = validation_env.step(1)
    assert pd.Timestamp(first_validation_step["fill_date"]).date() == (
        config.window.validation_start
    )


def _callback_run(
    tmp_path: Path,
    *,
    validation_frequency: int,
    milestones: tuple[int, ...],
    tensorboard: bool = False,
) -> PPOTrainingCallback:
    """Train 12 steps (three rollouts of 4) with the callback attached."""
    market, features = _synthetic_data()
    settings = EnvSettings(slippage_model="none", episode_length=4)
    training_env = DummyVecEnv(
        [
            lambda: Monitor(
                CryptoAllocEnv(features, market, settings=settings)
            )
            for _ in range(2)
        ]
    )
    validation_env = _validation_env()
    callback = PPOTrainingCallback(
        validation_env,
        tmp_path / "checkpoints",
        validation_frequency=validation_frequency,
        checkpoint_milestones=milestones,
    )
    model = PPO(
        "MlpPolicy",
        training_env,
        n_steps=2,
        batch_size=4,
        n_epochs=1,
        seed=7,
        device="cpu",
        tensorboard_log=str(tmp_path / "tensorboard") if tensorboard else None,
        verbose=0,
    )

    try:
        model.learn(total_timesteps=12, callback=callback)
    finally:
        training_env.close()
        validation_env.close()
    return callback


def _validation_env() -> CryptoAllocEnv:
    market, features = _synthetic_data()
    return CryptoAllocEnv(
        features,
        market,
        settings=EnvSettings(slippage_model="none", episode_length=6),
        random_start=False,
    )


def test_callback_logs_and_saves_checkpoints(tmp_path: Path):
    callback = _callback_run(
        tmp_path,
        validation_frequency=6,
        milestones=(4, 8),
        tensorboard=True,
    )

    assert callback.action_counts.sum() == 12
    assert [step for step, _ in callback.validation_evaluations] == [8, 12]
    event_files = list(
        (tmp_path / "tensorboard").rglob("events.out.tfevents.*")
    )
    assert event_files
    # Each point is plotted at the step it describes, not a rollout later.
    scalars = EventAccumulator(
        str(event_files[0].parent), size_guidance={"scalars": 0}
    )
    scalars.Reload()
    assert [
        (event.step, int(event.value))
        for event in scalars.Scalars("validation/eval_timesteps")
    ] == [(8, 8), (12, 12)]
    assert [
        (event.step, int(event.value))
        for event in scalars.Scalars("checkpoints/trained_timesteps_4")
    ] == [(4, 4)]
    for milestone, trained_timesteps in ((4, 4), (8, 8)):
        assert (
            tmp_path / "checkpoints" / f"checkpoint_{milestone}.zip"
        ).is_file()
        metadata = json.loads(
            (
                tmp_path / "checkpoints" / f"checkpoint_{milestone}.json"
            ).read_text(encoding="utf-8")
        )
        assert metadata["requested_timestep"] == milestone
        assert metadata["trained_timesteps"] == trained_timesteps


@pytest.mark.parametrize(
    ("frequency", "milestones", "evaluated", "saved"),
    [
        # A milestone between rollouts is saved at the next rollout start.
        (6, (5, 12), [8, 12], {5: 8, 12: 12}),
        # A frequency below the rollout size still validates once per rollout.
        (2, (), [4, 8, 12], {}),
        # Without an interval hit, the final policy is validated at the end.
        (100, (4,), [12], {4: 4}),
    ],
)
def test_callback_aligns_validation_and_checkpoints_to_rollouts(
    tmp_path: Path,
    frequency: int,
    milestones: tuple[int, ...],
    evaluated: list[int],
    saved: dict[int, int],
):
    callback = _callback_run(
        tmp_path, validation_frequency=frequency, milestones=milestones
    )

    assert [step for step, _ in callback.validation_evaluations] == evaluated
    assert callback.saved_milestones == tuple(sorted(saved))
    checkpoints = tmp_path / "checkpoints"
    for milestone, trained_timesteps in saved.items():
        assert (checkpoints / f"checkpoint_{milestone}.zip").is_file()
        assert json.loads(
            (checkpoints / f"checkpoint_{milestone}.json").read_text(
                encoding="utf-8"
            )
        ) == {
            "requested_timestep": milestone,
            "trained_timesteps": trained_timesteps,
        }
    if not saved:
        assert not checkpoints.exists()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"validation_frequency": 0, "checkpoint_milestones": (4,)},
            "validation_frequency must be positive",
        ),
        (
            {"validation_frequency": 4, "checkpoint_milestones": (4, 0)},
            "checkpoint milestones must be positive",
        ),
    ],
)
def test_callback_rejects_non_positive_settings(
    tmp_path: Path, kwargs: dict, message: str
):
    with pytest.raises(ValueError, match=message):
        PPOTrainingCallback(_validation_env(), tmp_path, **kwargs)


def test_callback_sorts_its_checkpoint_milestones(tmp_path: Path):
    callback = PPOTrainingCallback(
        _validation_env(),
        tmp_path,
        validation_frequency=4,
        checkpoint_milestones=(8, 4),
    )

    assert callback.checkpoint_milestones == (4, 8)


@pytest.mark.parametrize("action", [-1, 4])
def test_callback_rejects_an_action_outside_the_action_space(
    tmp_path: Path, action: int
):
    callback = PPOTrainingCallback(
        _validation_env(),
        tmp_path,
        validation_frequency=4,
        checkpoint_milestones=(),
    )
    callback.locals = {"actions": np.array([0, action]), "infos": []}

    with pytest.raises(ValueError, match="outside the action space"):
        callback._on_step()


def test_callback_diagnostics_use_fractions_and_basis_points(tmp_path: Path):
    class RecordingLogger:
        def __init__(self) -> None:
            self.values: dict[str, float] = {}

        def record(self, key: str, value: float) -> None:
            self.values[key] = value

    callback = PPOTrainingCallback(
        _validation_env(),
        tmp_path,
        validation_frequency=4,
        checkpoint_milestones=(),
    )
    logger = RecordingLogger()
    callback.model = SimpleNamespace(logger=logger)
    assert callback.diagnostics() == {
        "action_frequencies": [0.0, 0.0, 0.0, 0.0],
        "policy_collapse": False,
        "training_mean_turnover_per_day": None,
        "training_mean_cost_bps_per_day": None,
    }

    callback.locals = {
        "actions": np.array([1, 1]),
        "infos": [
            {"turnover": 1.0, "fee": 0.001, "slippage": 0.0005},
            {"turnover": 0.0, "fee": 0.0, "slippage": 0.0},
        ],
    }
    assert callback._on_step() is True
    collapsed = callback.diagnostics()

    assert collapsed["action_frequencies"] == [0.0, 1.0, 0.0, 0.0]
    assert collapsed["policy_collapse"] is True
    # (1.0 + 0.0) / 2 traded; (15 bp + 0 bp) / 2 per day.
    assert collapsed["training_mean_turnover_per_day"] == pytest.approx(0.5)
    assert collapsed["training_mean_cost_bps_per_day"] == pytest.approx(7.5)
    assert logger.values["actions/frequency_1"] == 1.0
    assert logger.values["training/mean_cost_bps_per_day"] == pytest.approx(
        7.5
    )

    callback.locals = {
        "actions": np.array([0, 2]),
        "infos": [
            {"turnover": 0.0, "fee": 0.0, "slippage": 0.0},
            {"turnover": 0.0, "fee": 0.0, "slippage": 0.0},
        ],
    }
    callback._on_step()
    spread = callback.diagnostics()

    assert spread["action_frequencies"] == [0.25, 0.5, 0.25, 0.0]
    assert spread["policy_collapse"] is False


def test_seed_run_writes_metrics_and_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config = _small_config()
    data = _synthetic_training_data()
    monkeypatch.setattr(train_ppo, "prepare_fold_data", lambda *_: data)
    ledger_path = tmp_path / "ledger.csv"

    result = run_seed(
        config,
        CONFIG_PATH,
        "abc123",
        TrialLedger(ledger_path),
        artifact_root=tmp_path,
    )

    model_dir = Path(result.model_dir)
    assert (model_dir / "final_policy.zip").is_file()
    assert (model_dir / "config.yaml").is_file()
    assert (model_dir / "scaler.json").is_file()
    metrics = json.loads(
        (model_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["seed"] == config.seed
    assert set(metrics["baselines"]) == {
        "buy_and_hold_btc",
        "equal_weight_btc_eth",
    }

    with ledger_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["config_hash"] == config.config_hash
    assert rows[0]["checkpoint"] == str(result.checkpoint)
    expected_sharpe = result.policy.sharpe
    assert rows[0]["sharpe"] == (
        "" if expected_sharpe is None else str(expected_sharpe)
    )


def test_failed_seed_run_is_appended_to_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config = _small_config()

    def fail_preparation(*_args):
        raise ValueError("synthetic preparation failure")

    monkeypatch.setattr(train_ppo, "prepare_fold_data", fail_preparation)
    ledger_path = tmp_path / "ledger.csv"

    with pytest.raises(ValueError, match="synthetic preparation failure"):
        run_seed(
            config,
            CONFIG_PATH,
            "abc123",
            TrialLedger(ledger_path),
            artifact_root=tmp_path,
        )

    with ledger_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["status"] == "crashed"
    assert rows[0]["error"] == "ValueError: synthetic preparation failure"


def test_crash_after_training_keeps_the_saved_checkpoint_in_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data = _synthetic_training_data()
    monkeypatch.setattr(train_ppo, "prepare_fold_data", lambda *_: data)

    def fail_baselines(*_args):
        raise ValueError("synthetic baseline failure")

    monkeypatch.setattr(train_ppo, "evaluate_baselines", fail_baselines)
    ledger_path = tmp_path / "ledger.csv"

    with pytest.raises(ValueError, match="synthetic baseline failure"):
        run_seed(
            _small_config(),
            CONFIG_PATH,
            "abc123",
            TrialLedger(ledger_path),
            artifact_root=tmp_path,
        )

    with ledger_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["status"] for row in rows] == ["crashed"]
    assert rows[0]["timesteps"] == "8"
    assert rows[0]["checkpoint"] == "8"


def test_exit_that_is_not_an_exception_is_recorded_as_aborted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def exit_run(*_args):
        raise SystemExit(3)

    monkeypatch.setattr(train_ppo, "prepare_fold_data", exit_run)
    ledger_path = tmp_path / "ledger.csv"

    with pytest.raises(SystemExit):
        run_seed(
            _small_config(),
            CONFIG_PATH,
            "abc123",
            TrialLedger(ledger_path),
            artifact_root=tmp_path,
        )

    with ledger_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["status"] for row in rows] == ["aborted"]
    assert rows[0]["error"] == "SystemExit: 3"
    assert rows[0]["sharpe"] == ""


def test_seed_summary_uses_median_and_iqr():
    runs = [
        _run_result(seed, sharpe)
        for seed, sharpe in ((7, 1.0), (8, 3.0), (9, 5.0))
    ]

    summary = summarize_runs(runs)

    assert summary["sharpe"] == {
        "median": 3.0,
        "q25": 2.0,
        "q75": 4.0,
        "iqr": 2.0,
    }


def test_seed_summary_skips_undefined_metrics():
    undefined = dict.fromkeys(("median", "q25", "q75", "iqr"))

    mixed = summarize_runs(
        [_run_result(7, 1.0), _run_result(8, None), _run_result(9, 3.0)]
    )
    none_defined = summarize_runs([_run_result(7, None), _run_result(8, None)])
    no_runs = summarize_runs([])

    assert mixed["sharpe"] == {
        "median": 2.0,
        "q25": 1.5,
        "q75": 2.5,
        "iqr": 1.0,
    }
    assert none_defined["sharpe"] == undefined
    assert none_defined["sortino"]["median"] == 0.2
    assert set(no_runs) == set(METRIC_FIELDS)
    assert all(values == undefined for values in no_runs.values())


def test_summary_and_ledger_use_the_same_metric_columns():
    assert METRIC_FIELDS == LEDGER_METRIC_FIELDS


def test_format_metric_shows_undefined_values_as_na():
    assert format_metric(None) == "n/a"
    assert format_metric(0.123456) == "0.1235"
    assert format_metric(-2) == "-2.0000"


def test_print_summary_aligns_metrics_and_marks_undefined_ones(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    baseline = PerformanceMetrics(
        annualized_return=0.5,
        sharpe=1.25,
        sortino=None,
        max_drawdown=-0.2,
        turnover=1.0,
        total_costs=0.001,
        time_in_market=1.0,
    )
    diagnostics = {
        "action_frequencies": [0.5, 0.5, 0.0, 0.0],
        "policy_collapse": False,
        "training_mean_turnover_per_day": 0.25,
        "training_mean_cost_bps_per_day": 3.5,
    }
    runs = [
        replace(
            _run_result(seed, sharpe),
            baselines={"buy_and_hold_btc": baseline},
            diagnostics=diagnostics,
        )
        for seed, sharpe in ((7, None), (8, 3.0))
    ]
    summary_path = tmp_path / "summary.json"

    print_summary(runs, summarize_runs(runs), summary_path)

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Fold-1 validation only: descriptive")
    assert lines[1] == " | ".join(
        f"{heading:>20}" for heading in ("strategy", *METRIC_FIELDS)
    )
    assert lines[2] == " | ".join(
        f"{value:>20}"
        for value in (
            "PPO seed 7",
            "0.1000",
            "n/a",
            "0.2000",
            "-0.1000",
            "1.0000",
            "0.0100",
            "0.5000",
        )
    )
    assert lines[3].split(" | ")[2].strip() == "3.0000"
    # Baselines come from the first run only, once each.
    assert [line for line in lines if "buy_and_hold_btc" in line] == [
        " | ".join(
            f"{value:>20}"
            for value in (
                "buy_and_hold_btc",
                "0.5000",
                "1.2500",
                "n/a",
                "-0.2000",
                "1.0000",
                "0.0010",
                "1.0000",
            )
        )
    ]
    assert "PPO sharpe median=3.0000, IQR=[3.0000, 3.0000]" in lines
    assert (
        "Seed 7 diagnostics: action frequencies=[0.5, 0.5, 0.0, 0.0]; "
        "policy collapse=False; training mean turnover/day=0.25; "
        "training mean cost (bp/day)=3.5; TensorBoard=runs"
    ) in lines
    assert lines[-1] == f"Run summary: {summary_path}"


def test_print_summary_without_runs_prints_only_undefined_summaries(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    print_summary([], summarize_runs([]), tmp_path / "summary.json")

    lines = capsys.readouterr().out.splitlines()
    assert "PPO sharpe median=n/a, IQR=[n/a, n/a]" in lines
    assert not any(line.startswith("PPO seed") for line in lines)
    assert lines[-1].startswith("Run summary:")


def _synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = daily_index(24, "2020-01-01")
    steps = np.arange(len(dates))
    bars = []
    for index in range(2):
        close = 100.0 + index * 10 + steps**2
        bars.append(ohlc(np.concatenate(([close[0]], close[:-1])), close))
    return market_frame(dates, *bars), zero_features(dates)


def _small_config():
    config = load_config(CONFIG_PATH)
    ppo = replace(config.ppo, n_steps=2, batch_size=4, n_epochs=1)
    return replace(
        config,
        seed=7,
        slippage_model="none",
        episode_length=4,
        total_timesteps=8,
        checkpoint_milestones=(4, 8),
        ppo=ppo,
    )


def _synthetic_training_data() -> TrainingData:
    market, features = _synthetic_data()
    validation_start = features.index[12]
    return TrainingData(
        training_market=market.loc[
            market["timestamp"] < validation_start
        ].copy(),
        training_features=features.iloc[:12].copy(),
        validation_market=market,
        validation_features=features.iloc[11:19].copy(),
        scaler=FoldScaler().fit(features.iloc[:12]),
    )


def _run_result(seed: int, sharpe: float | None) -> RunResult:
    return RunResult(
        run_id=f"run-{seed}",
        seed=seed,
        config_hash="a" * 64,
        trained_timesteps=50_176,
        checkpoint=50_000,
        validation_days=92,
        policy=PerformanceMetrics(
            annualized_return=0.1,
            sharpe=sharpe,
            sortino=0.2,
            max_drawdown=-0.1,
            turnover=1.0,
            total_costs=0.01,
            time_in_market=0.5,
        ),
        baselines={},
        diagnostics={},
        model_dir="models",
        tensorboard_dir="runs",
    )
