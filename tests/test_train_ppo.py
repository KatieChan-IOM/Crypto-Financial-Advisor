"""Tests for the PPO training workflow and its reporting.

They cover the fold-1 data slices, PPOTrainingCallback (diagnostics,
validation and checkpoint timing), a single run_seed and the cross-seed
summary and its printed form. Training tests use a tiny synthetic market and
a shrunken config so each run takes seconds. The _synthetic_* and
_small_config builders at the bottom are also used by
test_training_run, test_training_model and test_shap_smoke.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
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
from advisor.eval import PerformanceMetrics, calculate_metrics
from advisor.features import FoldScaler
from advisor.ledger import METRIC_FIELDS as LEDGER_METRIC_FIELDS
from advisor.ledger.trial import TrialLedger
from advisor.training import run as train_ppo
from advisor.training.callback import PPOTrainingCallback
from advisor.training.daily import (
    DAILY_FILE,
    POLICY_STRATEGY,
    read_daily_paths,
)
from advisor.training.fold import TrainingData, prepare_fold_data
from advisor.training.run import evaluate_baselines, run_seed
from advisor.training.summary import (
    METRIC_FIELDS,
    PairedSharpeTest,
    RandomPolicyNull,
    RunResult,
    ScenarioResult,
    StrategyStatistics,
    format_metric,
    print_summary,
    summarize_runs,
)
from tests.helpers import daily_index, market_frame, ohlc, zero_features

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "proto.yaml"


def test_fold_slices_preserve_validation_fill_timing():
    """Fold-1 slices keep the configured edges; validation starts a day early.

    The preceding close supplies the first validation decision, which is
    filled on validation_start, so no validation day is lost and no
    return uses data outside the window. Features are scaled on the training
    rows only. This reads the committed snapshot, because it checks the real
    configured window.
    """
    config = load_config(CONFIG_PATH)
    data = prepare_fold_data(config, ROOT / "data" / "snapshots")

    # 16 Oct 2017 to 16 May 2019 inclusive.
    assert len(data.training_features) == 578
    assert data.training_features.index[0].date() == config.window.train_start
    assert data.training_features.index[-1].date() == (
        config.window.train_end - pd.Timedelta(days=1)
    )
    # 92 validation days plus the preceding day that supplies the first
    # decision.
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
    # The market keeps the whole history so trailing slippage is defined.
    assert data.validation_market["timestamp"].min().date() == (
        config.window.data_start
    )
    assert data.validation_market["timestamp"].max().date() == (
        config.window.validation_end - pd.Timedelta(days=1)
    )
    baselines = evaluate_baselines(config, data)
    assert set(baselines) == {
        "buy_and_hold_btc",
        "equal_weight_btc_eth",
        "buy_and_hold_eth",
        "cash",
    }
    # Cash never moves, so it is the one reference without a Sharpe ratio.
    assert baselines["cash"].sharpe is None
    assert all(
        metrics.sharpe is not None
        for name, metrics in baselines.items()
        if name != "cash"
    )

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
    """Train 12 steps (three rollouts of 4) with the callback attached.

    Two environments of two steps each make a 4-step rollout, so rollouts
    start at steps 0, 4 and 8 and training ends at 12. tensorboard turns
    on SB3's TensorBoard output, which the callback writes scalars to.
    """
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
    """Return a deterministic six-step validation environment.

    It starts at the first row (random_start=False) like the real
    validation episode, so every evaluation sees the same days.
    """
    market, features = _synthetic_data()
    return CryptoAllocEnv(
        features,
        market,
        settings=EnvSettings(slippage_model="none", episode_length=6),
        random_start=False,
    )


def test_callback_logs_and_saves_checkpoints(tmp_path: Path):
    """Validation and checkpoints happen at rollout starts, logged there.

    With a frequency of 6 and milestones 4 and 8, validation runs at steps 8
    and 12 and both checkpoints record the steps trained when they were saved.
    TensorBoard points sit at the step they describe, not one rollout late,
    which would mis-label the x-axis.
    """
    callback = _callback_run(
        tmp_path,
        validation_frequency=6,
        milestones=(4, 8),
        tensorboard=True,
    )

    assert callback.action_counts.sum() == 12
    # Rollouts start at 0, 4 and 8: frequency 6 first fires at 8, and the end
    # of training validates the final policy at 12.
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
    """Validation and milestones snap to rollout starts, whatever the setting.

    The cases pair a validation frequency and checkpoint milestones with the
    steps at which validation ran (evaluated) and, per milestone saved,
    the steps trained when it was saved (saved). Rollouts start at 0, 4
    and 8 and training ends at 12.
    """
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
    """A zero validation frequency or non-positive milestone is rejected.

    The cases are the invalid constructor arguments and the message expected.
    """
    with pytest.raises(ValueError, match=message):
        PPOTrainingCallback(_validation_env(), tmp_path, **kwargs)


def test_callback_sorts_its_checkpoint_milestones(tmp_path: Path):
    """Milestones given out of order are stored in increasing order.

    Checkpoints are then saved and reported in step order.
    """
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
    """An action index below 0 or above 3 raises instead of being tallied.

    The parameter is an index just outside either end of the four-action
    space. Tallying it would silently skew the action frequencies.
    """
    callback = PPOTrainingCallback(
        _validation_env(),
        tmp_path,
        validation_frequency=4,
        checkpoint_milestones=(),
    )
    # SB3 fills locals during learn; set directly to drive one step.
    callback.locals = {"actions": np.array([0, action]), "infos": []}

    with pytest.raises(ValueError, match="outside the action space"):
        callback._on_step()


def test_callback_diagnostics_use_fractions_and_basis_points(tmp_path: Path):
    """Diagnostics report action shares as fractions and costs in basis points.

    It also checks the empty state (undefined means), that one action taking
    every step counts as policy collapse while a spread does not, and that the
    values reach the logger under their TensorBoard keys.
    """

    class RecordingLogger:
        """Stand-in for SB3's logger that keeps the latest value per key.

        It replaces the real Logger, which needs a training run to set
        up. It has no output formats or dumping, only record.
        """

        def __init__(self) -> None:
            """Start with nothing recorded."""
            self.values: dict[str, float] = {}

        def record(self, key: str, value: float) -> None:
            """Remember value under key, replacing any earlier one."""
            self.values[key] = value

    callback = PPOTrainingCallback(
        _validation_env(),
        tmp_path,
        validation_frequency=4,
        checkpoint_milestones=(),
    )
    logger = RecordingLogger()
    # The callback reads logger through model, so a bare namespace
    # carrying the recorder is enough.
    callback.model = SimpleNamespace(logger=logger)
    assert callback.diagnostics() == {
        "action_frequencies": [0.0, 0.0, 0.0, 0.0],
        "training_mean_turnover_per_day": None,
        "training_mean_cost_bps_per_day": None,
        "final_rollout_action_frequencies": [0.0, 0.0, 0.0, 0.0],
        "final_rollout_turnover_per_day": None,
        "final_rollout_cost_bps_per_day": None,
        "policy_collapse": False,
        "final_policy_entropy": None,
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
    assert collapsed["final_rollout_action_frequencies"] == [0, 1, 0, 0]
    assert collapsed["policy_collapse"] is True
    # (1.0 + 0.0) / 2 traded; (15 bp + 0 bp) / 2 per day.
    assert collapsed["training_mean_turnover_per_day"] == pytest.approx(0.5)
    assert collapsed["training_mean_cost_bps_per_day"] == pytest.approx(7.5)
    assert collapsed["final_rollout_turnover_per_day"] == pytest.approx(0.5)
    assert logger.values["actions/frequency_1"] == 1.0
    assert logger.values["actions/rollout_frequency_1"] == 1.0
    assert logger.values["training/mean_cost_bps_per_day"] == pytest.approx(
        7.5
    )

    # A new rollout restarts the latest-rollout tallies only.
    callback._on_rollout_start()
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
    assert spread["final_rollout_action_frequencies"] == [0.5, 0, 0.5, 0]
    assert spread["final_rollout_turnover_per_day"] == 0.0
    assert spread["policy_collapse"] is False
    assert spread["training_mean_turnover_per_day"] == pytest.approx(0.25)

    # A collapse at the end of training is visible although the run as a
    # whole has not collapsed: the whole-run shares dilute it.
    callback._on_rollout_start()
    callback.locals = {
        "actions": np.array([3, 3]),
        "infos": [
            {"turnover": 0.0, "fee": 0.0, "slippage": 0.0},
            {"turnover": 0.0, "fee": 0.0, "slippage": 0.0},
        ],
    }
    callback._on_step()
    late = callback.diagnostics()

    assert late["policy_collapse"] is True
    assert max(late["action_frequencies"]) < 0.99


def test_callback_records_the_final_policy_entropy_and_rollout(
    tmp_path: Path,
):
    """Training ends with the last rollout's action shares and entropy.

    The run is three 4-step rollouts. The final policy's mean entropy is
    positive and at most ln 4 (the entropy of four equally likely actions),
    and the latest-rollout shares cover exactly that rollout's 4 steps, while
    the whole-run tally covers all 12.
    """
    callback = _callback_run(tmp_path, validation_frequency=100, milestones=())
    diagnostics = callback.diagnostics()

    entropy = diagnostics["final_policy_entropy"]
    assert isinstance(entropy, float)
    assert 0.0 < entropy <= np.log(4) + 1e-6
    assert callback.rollout_action_counts.sum() == 4
    assert callback.action_counts.sum() == 12
    assert sum(diagnostics["final_rollout_action_frequencies"]) == (
        pytest.approx(1.0)
    )


def test_final_policy_entropy_is_skipped_without_a_filled_rollout_buffer(
    tmp_path: Path,
):
    """No entropy is stored for a foreign model or before any rollout.

    A model that is not an on-policy SB3 algorithm has no rollout buffer, and
    a PPO that has not collected a rollout has an empty one; both leave the
    entropy unset rather than reading stale or missing observations.
    """
    market, features = _synthetic_data()
    settings = EnvSettings(slippage_model="none", episode_length=4)
    training_env = DummyVecEnv(
        [lambda: CryptoAllocEnv(features, market, settings=settings)]
    )
    callback = PPOTrainingCallback(
        _validation_env(),
        tmp_path,
        validation_frequency=4,
        checkpoint_milestones=(),
    )
    try:
        callback.model = SimpleNamespace()
        callback._record_final_policy_entropy()
        assert callback.final_policy_entropy is None

        callback.model = PPO(
            "MlpPolicy", training_env, n_steps=2, batch_size=2, device="cpu"
        )
        callback._record_final_policy_entropy()
        assert callback.final_policy_entropy is None
    finally:
        training_env.close()


def test_seed_run_writes_metrics_and_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A successful seed writes its artefacts and exactly one OK row.

    The model directory holds the final policy, config copy, scaler and
    metrics with both baselines, and the ledger row agrees with the returned
    result (hash, checkpoint and Sharpe).
    """
    config = _small_config()
    data = _synthetic_training_data()
    # Patched on advisor.training.run, the module that looks the name up;
    # patching advisor.training.fold would leave this reference intact.
    monkeypatch.setattr(train_ppo, "prepare_fold_data", lambda *_: data)
    ledger_path = tmp_path / "ledger.csv"

    result = run_seed(
        config,
        CONFIG_PATH,
        "abc123",
        TrialLedger(ledger_path),
        # Keeps models and TensorBoard runs out of the real repository.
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
    references = {
        "buy_and_hold_btc",
        "equal_weight_btc_eth",
        "buy_and_hold_eth",
        "cash",
    }
    assert set(metrics["baselines"]) == references
    # Both random-policy nulls are saved with the policy's rank in each.
    assert set(metrics["random_nulls"]) == {"uniform", "matched_switching"}
    uniform = metrics["random_nulls"]["uniform"]
    assert uniform["draws"] == 1000
    assert uniform["switch_probability"] == 1.0
    assert 0.0 <= uniform["policy_cumulative_return_rank"] <= 1.0
    assert (
        0.0
        <= metrics["random_nulls"]["matched_switching"]["switch_probability"]
        <= 1.0
    )
    diagnostics = metrics["diagnostics"]
    # The validation shares cover the policy's seven decisions.
    assert sum(diagnostics["validation_action_frequencies"]) == (
        pytest.approx(1.0)
    )
    assert sum(diagnostics["final_rollout_action_frequencies"]) == (
        pytest.approx(1.0)
    )
    assert diagnostics["final_policy_entropy"] > 0
    assert "train_minus_validation_sharpe" in diagnostics
    # The saved daily file reproduces the reported metrics of every strategy.
    daily = read_daily_paths(model_dir / DAILY_FILE)
    assert set(daily["strategy"]) == {POLICY_STRATEGY, *references}
    expected = {POLICY_STRATEGY: result.policy, **result.baselines}
    for strategy, strategy_metrics in expected.items():
        rows = daily[daily["strategy"] == strategy]
        assert len(rows) == 7
        assert (
            calculate_metrics(
                rows["portfolio_return"].to_numpy(),
                rows["turnover"].to_numpy(),
                rows["costs"].to_numpy(),
                rows[["btc_weight", "eth_weight"]].to_numpy(),
            )
            == strategy_metrics
        )
        saved = metrics["strategy_statistics"][strategy]
        assert saved["cumulative_return"] == pytest.approx(
            np.prod(1 + rows["portfolio_return"].to_numpy()) - 1
        )
    assert set(metrics["paired_tests"]) <= set(result.baselines)
    assert set(result.strategy_statistics) == set(expected)
    # The run's own costs are fee-only here, so that scenario is the main run.
    scenarios = metrics["cost_scenarios"]
    assert list(scenarios) == [
        "fee_only",
        "fixed_bps",
        "fixed_bps_doubled",
        "corwin_schultz",
        "corwin_schultz_daily",
    ]
    assert scenarios["fee_only"]["policy"] == asdict(result.policy)
    assert set(scenarios["fixed_bps"]["baselines"]) == references

    with ledger_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["config_hash"] == config.config_hash
    assert rows[0]["checkpoint"] == str(result.checkpoint)
    expected_sharpe = result.policy.sharpe
    # An undefined Sharpe is written as an empty cell.
    assert rows[0]["sharpe"] == (
        "" if expected_sharpe is None else str(expected_sharpe)
    )


def test_failed_seed_run_is_appended_to_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A failure before training still leaves a crashed ledger row.

    The error is recorded as Type: message and the exception still
    propagates, so a failed trial counts towards the trial total.
    """
    config = _small_config()

    def fail_preparation(*_args):
        """Fail in place of prepare_fold_data, the first step of a run."""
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
    """A crash after training keeps the latest saved checkpoint in the ledger.

    Training and both checkpoints are done before the failure, so the row
    still records its timesteps and checkpoint instead of losing them.
    """
    data = _synthetic_training_data()
    monkeypatch.setattr(train_ppo, "prepare_fold_data", lambda *_: data)

    def fail_baselines(*_args):
        """Fail in place of evaluate_baselines, which follows training."""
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
    # One rollout (4 environments x 2 steps) trains all 8 steps, and both
    # milestones (4 and 8) are saved at its end; the latest milestone is 8.
    assert rows[0]["timesteps"] == "8"
    assert rows[0]["checkpoint"] == "8"


def test_exit_that_is_not_an_exception_is_recorded_as_aborted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A SystemExit is recorded as aborted and then propagates.

    It is not an Exception, so a handler for Exception alone would
    leave the trial unrecorded or read as ok. Metrics stay empty.
    """

    def exit_run(*_args):
        """Exit in place of prepare_fold_data, as a sys.exit would."""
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
    """Seed summaries give the median and interquartile range.

    Sharpes 1, 3 and 5 interpolate linearly to quartiles 2 and 4.
    """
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
    """An undefined metric is left out of its own summary, not counted as 0.

    A seed whose Sharpe is undefined must neither crash the summary nor drag
    the median down. With no defined value, or no runs, every statistic is
    None.
    """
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
    """The summary and the ledger list the same metrics in the same order.

    Otherwise a metric could be reported without being recorded, or the
    reverse.
    """
    assert METRIC_FIELDS == LEDGER_METRIC_FIELDS


def test_format_metric_shows_undefined_values_as_na():
    """Metrics print to four decimal places and an undefined one as n/a."""
    assert format_metric(None) == "n/a"
    assert format_metric(0.123456) == "0.1235"
    assert format_metric(-2) == "-2.0000"


def test_print_summary_aligns_metrics_and_marks_undefined_ones(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    """The printed summary aligns its columns, marks gaps and states its limit.

    Seed 7 has an undefined Sharpe, so the table shows n/a and the median
    uses seed 8 alone. The first line reminds readers that fold-1 validation
    is descriptive only.
    """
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
        "final_rollout_action_frequencies": [0.0, 1.0, 0.0, 0.0],
        "final_policy_entropy": 0.75,
        "validation_action_frequencies": [0.25, 0.75, 0.0, 0.0],
        "train_minus_validation_sharpe": 1.5,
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
    assert (
        "Seed 7 final policy: last-rollout action frequencies="
        "[0.0, 1.0, 0.0, 0.0]; entropy=0.75; validation action "
        "frequencies=[0.25, 0.75, 0.0, 0.0]; train minus validation Sharpe "
        "(overfitting check only)=1.5"
    ) in lines
    assert lines[-1] == f"Run summary: {summary_path}"
    # Without statistics the uncertainty section is omitted altogether.
    assert not any("Sharpe uncertainty" in line for line in lines)


def test_print_summary_lists_intervals_and_paired_tests(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    """Each strategy's interval and each paired test are printed once.

    The policy is listed per seed, the baselines only from the first run, and
    an undefined Sharpe (the policy of seed 8 never varied) prints as n/a.
    """
    first = replace(
        _run_result(7, 1.0),
        diagnostics=_printable_diagnostics(),
        strategy_statistics={
            "ppo": StrategyStatistics(0.1, 1.5, 2.0, -2.0, 5.0),
            "buy_and_hold_btc": StrategyStatistics(0.2, 2.5, 2.1, -1.0, 6.0),
        },
        paired_tests={"buy_and_hold_btc": PairedSharpeTest(-1.0, 1.5, 0.5)},
    )
    second = replace(
        _run_result(8, None),
        diagnostics=_printable_diagnostics(),
        strategy_statistics={
            "ppo": StrategyStatistics(0.0, None, None, None, None),
            "buy_and_hold_btc": StrategyStatistics(9.0, 9.0, 9.0, 9.0, 9.0),
        },
    )

    print_summary(
        [first, second], summarize_runs([first, second]), tmp_path / "s.json"
    )

    lines = capsys.readouterr().out.splitlines()
    assert (
        "Return and annualised Sharpe uncertainty (95% circular block "
        "bootstrap interval; descriptive only):"
    ) in lines
    assert (
        "  PPO seed 7: cumulative return=0.1000; Sharpe=1.5000, "
        "SE=2.0000, interval=[-2.0000, 5.0000]"
    ) in lines
    assert (
        "  PPO seed 8: cumulative return=0.0000; Sharpe=n/a, SE=n/a, "
        "interval=[n/a, n/a]"
    ) in lines
    assert [
        line for line in lines if line.startswith("  buy_and_hold_btc:")
    ] == [
        "  buy_and_hold_btc: cumulative return=0.2000; Sharpe=2.5000, "
        "SE=2.1000, interval=[-1.0000, 6.0000]"
    ]
    assert (
        "  PPO seed 7 vs buy_and_hold_btc: difference=-1.0000, "
        "SE=1.5000, p=0.5000"
    ) in lines
    assert sum("Ledoit-Wolf tests" in line for line in lines) == 1


def test_print_summary_lists_the_random_policy_nulls(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    """Each null is described, then every policy's rank in it is printed.

    The uniform null is printed once (it does not depend on the seed), the
    matched-switching null once per seed with that seed's switching rate, and
    an undefined Sharpe rank prints as n/a.
    """

    def null(switch_probability: float, sharpe_rank: float | None):
        """Build a null with fixed percentiles and the given ranks."""
        return RandomPolicyNull(
            draws=1000,
            seed=0,
            switch_probability=switch_probability,
            sharpe_percentiles={"p05": -2.0, "p50": -1.0, "p95": 1.0},
            cumulative_return_percentiles={"p05": -0.4, "p95": 0.1},
            turnover_percentiles={"p50": 80.0},
            total_costs_percentiles={},
            policy_sharpe_rank=sharpe_rank,
            policy_cumulative_return_rank=0.75,
        )

    runs = [
        replace(
            _run_result(seed, 1.0),
            diagnostics=_printable_diagnostics(),
            random_nulls={
                "uniform": null(1.0, 0.9),
                "matched_switching": null(0.25, rank),
            },
        )
        for seed, rank in ((7, 0.6), (8, None))
    ]

    print_summary(runs, summarize_runs(runs), tmp_path / "s.json")

    lines = capsys.readouterr().out.splitlines()
    uniform_headers = [line for line in lines if "null, uniform" in line]
    assert uniform_headers == [
        "Random-policy null, uniform (1000 random policies, a fresh uniform "
        "action every day; same days, fees and slippage):"
    ]
    assert (
        "Random-policy null, matched_switching (1000 random policies, PPO "
        "seed 8's switching rate, p=0.2500; same days, fees and slippage):"
    ) in lines
    assert "  Sharpe: p05=-2.0000, p50=-1.0000, p95=1.0000" in lines
    assert "  cumulative return: p05=-0.4000, p95=0.1000" in lines
    assert "  turnover: p50=80.0000" in lines
    assert "  total costs: n/a" in lines
    assert (
        "  PPO seed 7 beats 0.6000 of matched_switching random policies on "
        "Sharpe and 0.7500 on cumulative return"
    ) in lines
    assert (
        "  PPO seed 8 beats n/a of matched_switching random policies on "
        "Sharpe and 0.7500 on cumulative return"
    ) in lines


def test_print_summary_lists_each_slippage_scenario(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    """Each scenario shows the median policy Sharpe and the references.

    The policy is the median over seeds that have a Sharpe ratio (seed 9's
    is undefined and is left out), the references come from the first run,
    and nothing is printed for runs without scenarios.
    """

    def metrics(sharpe: float | None) -> PerformanceMetrics:
        """Return metrics with the given Sharpe ratio and fixed others."""
        return PerformanceMetrics(0.0, sharpe, None, -0.1, 1.0, 0.01, 1.0)

    def scenario(policy: float | None, btc: float) -> ScenarioResult:
        """Return a scenario with a policy Sharpe and a BTC reference."""
        return ScenarioResult(
            policy=metrics(policy),
            baselines={
                "buy_and_hold_btc": metrics(btc),
                "cash": metrics(None),
            },
        )

    runs = [
        replace(
            _run_result(seed, 1.0),
            diagnostics=_printable_diagnostics(),
            cost_scenarios={
                "fee_only": scenario(policy, 1.5),
                "fixed_bps": scenario(policy - 1.0 if policy else None, 1.25),
            },
        )
        for seed, policy in ((7, 2.0), (8, 4.0), (9, None))
    ]

    print_summary(runs, summarize_runs(runs), tmp_path / "s.json")

    lines = capsys.readouterr().out.splitlines()
    assert (
        "Sharpe ratio under each slippage scenario (the policy is replayed, "
        "not retrained; PPO is the median over seeds):"
    ) in lines
    assert "  fee_only: PPO 3.0000; buy_and_hold_btc 1.5000, cash n/a" in lines
    assert (
        "  fixed_bps: PPO 2.0000; buy_and_hold_btc 1.2500, cash n/a" in lines
    )
    print_summary([], summarize_runs([]), tmp_path / "s.json")
    assert "slippage scenario" not in capsys.readouterr().out


def test_print_summary_without_runs_prints_only_undefined_summaries(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    """With no successful runs the summary shows n/a and no seed rows.

    It still ends with the summary path, so a batch in which every seed
    failed is reported cleanly.
    """
    print_summary([], summarize_runs([]), tmp_path / "summary.json")

    lines = capsys.readouterr().out.splitlines()
    assert "PPO sharpe median=n/a, IQR=[n/a, n/a]" in lines
    assert not any(line.startswith("PPO seed") for line in lines)
    assert lines[-1].startswith("Run summary:")


def _synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return 24 days of two-coin bars and matching all-zero features.

    Each open equals the previous close, as in a market that trades around
    the clock, and the closes follow a fixed curve (100 + 10 * coin +
    t**2), so every run is deterministic. Features are zero because these
    tests check the training plumbing, not what the policy learns.
    """
    dates = daily_index(24, "2020-01-01")
    steps = np.arange(len(dates))
    bars = []
    for index in range(2):
        close = 100.0 + index * 10 + steps**2
        bars.append(ohlc(np.concatenate(([close[0]], close[:-1])), close))
    return market_frame(dates, *bars), zero_features(dates)


def _small_config():
    """Return the proto config shrunk to an eight-step, seconds-long run.

    n_envs stays at the proto value of 4, so n_steps=2 makes one
    8-step rollout, equal to total_timesteps; milestones 4 and 8 are both
    reached by it. Slippage is off because the 24-day synthetic market is
    shorter than the 30-day Corwin-Schultz window, which would stay
    undefined; slippage_window is 5 so the Corwin-Schultz cost scenarios
    every run reports are defined on it.
    """
    config = load_config(CONFIG_PATH)
    ppo = replace(config.ppo, n_steps=2, batch_size=4, n_epochs=1)
    return replace(
        config,
        seed=7,
        slippage_model="none",
        slippage_window=5,
        episode_length=4,
        total_timesteps=8,
        checkpoint_milestones=(4, 8),
        ppo=ppo,
    )


def _synthetic_training_data() -> TrainingData:
    """Split the synthetic market into 12 training days and a validation slice.

    Validation features start one row before validation_start (row 12), as
    in prepare_fold_data, so the fold has seven decision steps. The scaler
    is fitted on the training rows only. The training market stops before
    validation_start; the validation market is the full frame.
    """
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


def _printable_diagnostics() -> dict[str, object]:
    """Return a diagnostics mapping with every key print_summary reads."""
    return {
        "action_frequencies": [0.25] * 4,
        "policy_collapse": False,
        "training_mean_turnover_per_day": 0.5,
        "training_mean_cost_bps_per_day": 10.0,
        "final_rollout_action_frequencies": [0.25] * 4,
        "final_policy_entropy": 1.0,
        "validation_action_frequencies": [0.25] * 4,
        "train_minus_validation_sharpe": 0.5,
    }


def _run_result(seed: int, sharpe: float | None) -> RunResult:
    """Build a RunResult for seed whose policy Sharpe is sharpe.

    The other metrics are fixed. trained_timesteps (49 rollouts of 1,024
    steps) overshoots the 50,000 checkpoint, as whole rollouts overshoot a
    milestone.
    """
    return RunResult(
        run_id=f"run-{seed}",
        seed=seed,
        config_hash="a" * 64,
        experiment_hash="b" * 64,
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
