from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.config import load_config
from advisor.env import CryptoAllocEnv
from advisor.features import FoldScaler
from advisor.features.engineering import feature_columns
from advisor.ledger.trial import TrialLedger
from scripts import train_ppo
from scripts.train_ppo import (
    PPOTrainingCallback,
    RunResult,
    TrainingData,
    evaluate_baselines,
    prepare_fold_data,
    run_seed,
    summarize_runs,
)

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


def test_callback_logs_and_saves_checkpoints(tmp_path: Path):
    market, features = _synthetic_data()
    training_env = DummyVecEnv(
        [
            lambda: Monitor(
                CryptoAllocEnv(
                    features,
                    market,
                    slippage_model="none",
                    episode_length=4,
                )
            )
            for _ in range(2)
        ]
    )
    validation_env = CryptoAllocEnv(
        features,
        market,
        slippage_model="none",
        episode_length=6,
        random_start=False,
    )
    callback = PPOTrainingCallback(
        validation_env,
        tmp_path / "checkpoints",
        validation_frequency=6,
        checkpoint_milestones=(4, 8),
        n_envs=2,
        n_steps=2,
    )
    model = PPO(
        "MlpPolicy",
        training_env,
        n_steps=2,
        batch_size=4,
        n_epochs=1,
        seed=7,
        device="cpu",
        tensorboard_log=str(tmp_path / "tensorboard"),
        verbose=0,
    )

    try:
        model.learn(total_timesteps=8, callback=callback)
    finally:
        training_env.close()
        validation_env.close()

    assert callback.action_counts.sum() == 8
    assert [step for step, _ in callback.validation_evaluations] == [6, 8]
    assert list((tmp_path / "tensorboard").rglob("events.out.tfevents.*"))
    for milestone, trained_timesteps in ((4, 4), (8, 8)):
        assert (
            tmp_path / "checkpoints" / f"checkpoint_{milestone}.zip"
        ).is_file()
        metadata = json.loads(
            (
                tmp_path
                / "checkpoints"
                / f"checkpoint_{milestone}.json"
            ).read_text(encoding="utf-8")
        )
        assert metadata["requested_timestep"] == milestone
        assert metadata["trained_timesteps"] == trained_timesteps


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
    expected_sharpe = result.policy["sharpe"]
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


def _synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range(
        "2020-01-01", periods=24, freq="D", tz="UTC"
    )
    frames = []
    for index, symbol in enumerate(("BTC/USDT", "ETH/USDT")):
        close = 100.0 + index * 10 + np.arange(len(dates)) ** 2
        open_ = np.concatenate(([close[0]], close[:-1]))
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": dates,
                    "symbol": symbol,
                    "open": open_,
                    "high": np.maximum(open_, close) * 1.01,
                    "low": np.minimum(open_, close) * 0.99,
                    "close": close,
                    "volume": 100.0,
                }
            )
        )
    market = pd.concat(frames, ignore_index=True)
    features = pd.DataFrame(
        np.zeros((len(dates), 12)),
        index=dates,
        columns=feature_columns(),
    )
    return market, features


def _small_config():
    config = load_config(CONFIG_PATH)
    ppo = replace(config.ppo, n_steps=2, batch_size=4, n_epochs=1)
    return replace(
        config,
        seed=7,
        slippage_model="none",
        episode_length=4,
        total_timesteps=8,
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


def _run_result(seed: int, sharpe: float) -> RunResult:
    policy = {
        "annualized_return": 0.1,
        "sharpe": sharpe,
        "sortino": 0.2,
        "max_drawdown": -0.1,
        "turnover": 1.0,
        "total_costs": 0.01,
        "time_in_market": 0.5,
    }
    return RunResult(
        run_id=f"run-{seed}",
        seed=seed,
        config_hash="a" * 64,
        trained_timesteps=50_176,
        checkpoint=50_000,
        validation_days=92,
        policy=policy,
        baselines={},
        diagnostics={},
        model_dir="models",
        tensorboard_dir="runs",
    )
