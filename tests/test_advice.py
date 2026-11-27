"""Tests for the advisor (advisor.advice) and its command line (advise.py).

The advisor must give the policy's own action, explain it only with
concepts the policy actually responds to, refuse the sealed test period,
and build its track record from days already past. The tests use an
untrained policy on a small synthetic market dated before the proto
config's test block, so the guard behaves as it does on the real data.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.advice import (
    CLOSE_CALL_GAP,
    CONCEPTS,
    RISK_WARNING,
    Advice,
    Reason,
    TrackRecord,
    advice_dates,
    check_advice_date,
    concept_groups,
    format_advice,
    occlusion_importance,
    policy_probabilities,
    recommend,
)
from advisor.advice.advisor import _describe
from advisor.baselines import buy_and_hold_btc
from advisor.config import ExperimentConfig
from advisor.env import OBSERVATION_SIZE, CryptoAllocEnv
from advisor.eval import rollout_policy
from advisor.features import FoldScaler
from advisor.features.engineering import feature_columns
from advisor.training.fold import TrainingData
from advisor.training.model import build_ppo
from scripts import advise
from tests.helpers import random_market
from tests.test_train_ppo import _small_config

# Before the proto config's test block (17 August 2019), so check_advice_date
# accepts the validation days rather than refusing them as sealed.
START = "2019-07-01"
DAYS = 24


def _features(market: pd.DataFrame) -> pd.DataFrame:
    """Return random scaled-looking features on the market's days.

    Random rather than zero, so the market concepts differ from their
    training average and the occlusion check has something to remove.
    """
    dates = pd.DatetimeIndex(sorted(market["timestamp"].unique()))
    values = np.random.default_rng(3).normal(
        size=(len(dates), len(feature_columns()))
    )
    return pd.DataFrame(values, index=dates, columns=feature_columns())


@pytest.fixture
def config() -> ExperimentConfig:
    """The proto config shrunk to a seconds-long run (see _small_config)."""
    return _small_config()


@pytest.fixture
def data() -> TrainingData:
    """A fold with 12 training days and seven validation decision days.

    As in prepare_fold_data, the validation features start one row before
    validation_start and the validation market covers the whole history.
    """
    market = random_market(DAYS, seed=5, start=START)
    features = _features(market)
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


@pytest.fixture
def model(config: ExperimentConfig, data: TrainingData) -> Iterator[PPO]:
    """Yield an untrained PPO; the advisor's plumbing needs no training."""
    env = DummyVecEnv(
        [
            lambda: CryptoAllocEnv.from_config(
                config, data.training_features, data.training_market
            )
            for _ in range(config.ppo.n_envs)
        ]
    )
    yield build_ppo(config, env)
    env.close()


def _advice(**overrides: object) -> Advice:
    """Return a hand-built Advice for the formatting tests."""
    values: dict[str, object] = {
        "date": pd.Timestamp("2019-08-01", tz="UTC"),
        "action": 0,
        "alternative": 1,
        "probabilities": (0.6, 0.2, 0.1, 0.1),
        "holding": (0.0, 1.0, 0.0),
        "reasons": (
            Reason("BTC volatility", 0.2, "BTC's volatility is higher"),
            Reason("ETH recent trend", 0.1, "ETH's recent trend is weaker"),
        ),
        "importance": {"BTC volatility": 0.2, "ETH recent trend": 0.1},
        "low_confidence": False,
        "track_record": TrackRecord(
            start=pd.Timestamp("2019-05-17", tz="UTC"),
            days=77,
            advisor_return=0.075,
            advisor_max_drawdown=-0.233,
            btc_return=0.317,
            btc_max_drawdown=-0.279,
        ),
    }
    values.update(overrides)
    return Advice(**values)  # type: ignore[arg-type]


def test_concepts_cover_every_observation_entry_exactly_once() -> None:
    """The seven concepts partition the 12 features and three weights."""
    groups = concept_groups(feature_columns())

    assert (
        list(groups)
        == list(CONCEPTS)
        == [
            "BTC recent trend",
            "BTC volatility",
            "BTC trading activity",
            "ETH recent trend",
            "ETH volatility",
            "ETH trading activity",
            "current holding",
        ]
    )
    covered = sorted(index for group in groups.values() for index in group)
    assert covered == list(range(OBSERVATION_SIZE))
    # Four return windows per coin.
    assert len(groups["BTC recent trend"]) == 4


def test_each_market_concept_holds_one_coins_features_only() -> None:
    """A market concept never mixes coins, so its reason names one coin.

    With a shared concept, removing it could reset ETH's volume while the
    text described BTC's, an explanation that does not match the check.
    """
    columns = feature_columns()
    groups = concept_groups(columns)

    for concept, indices in groups.items():
        if concept == "current holding":
            continue
        coin = concept.split(" ")[0].lower()
        assert all(columns[index].startswith(f"{coin}_") for index in indices)


def test_concepts_reject_a_changed_feature_set() -> None:
    """A missing feature leaves an observation entry unexplained."""
    with pytest.raises(ValueError, match="exactly once"):
        concept_groups(feature_columns()[:-1])


def test_advice_dates_are_the_validation_decision_days(
    data: TrainingData,
) -> None:
    """Every validation row but the last, which is observed but not traded."""
    days = advice_dates(data)

    assert list(days) == list(data.validation_features.index[:-1])
    assert len(days) == 7


def test_the_sealed_test_period_is_refused(
    config: ExperimentConfig, data: TrainingData
) -> None:
    """The first test day and anything later are refused by name."""
    with pytest.raises(ValueError, match="sealed test period"):
        check_advice_date(config.window.test_start, config, data)
    with pytest.raises(ValueError, match="sealed test period"):
        check_advice_date("2024-01-01", config, data)


@pytest.mark.parametrize("row", [0, 10, -1])
def test_days_outside_the_validation_decisions_are_refused(
    config: ExperimentConfig, data: TrainingData, row: int
) -> None:
    """Training days, and the last row (observed only), get no advice."""
    day = data.validation_market["timestamp"].unique()[row]
    if row == -1:
        day = data.validation_features.index[-1]

    with pytest.raises(ValueError, match="available for the validation"):
        check_advice_date(day, config, data)


def test_dates_are_accepted_as_strings_dates_or_timestamps(
    config: ExperimentConfig, data: TrainingData
) -> None:
    """All forms give the same UTC-midnight decision day."""
    first = advice_dates(data)[0]

    for value in (first.date().isoformat(), first.date(), first):
        assert check_advice_date(value, config, data) == first


def test_the_recommendation_is_the_policys_own_action(
    model: PPO, config: ExperimentConfig, data: TrainingData
) -> None:
    """The advised action is SB3's deterministic one; the contrast is the
    most likely other action, and the probabilities are a distribution.
    """
    day = advice_dates(data)[3]

    advice = recommend(model, config, data, day)

    np.testing.assert_allclose(sum(advice.probabilities), 1.0, rtol=1e-6)
    others = [i for i in range(4) if i != advice.action]
    assert advice.alternative == max(
        others, key=lambda index: advice.probabilities[index]
    )
    observation = _observation_on(model, config, data, 3)
    assert advice.action == int(model.predict(observation, True)[0])
    assert advice.holding == tuple(observation[-3:])


def test_the_first_day_starts_in_cash_with_no_track_record(
    model: PPO, config: ExperimentConfig, data: TrainingData
) -> None:
    """Nothing has been followed yet on the first validation day."""
    advice = recommend(model, config, data, advice_dates(data)[0])

    assert advice.holding == (1.0, 0.0, 0.0)
    assert advice.track_record is None


@pytest.mark.parametrize("step", [1, 4, 6])
def test_the_track_record_matches_the_validation_rollout(
    model: PPO, config: ExperimentConfig, data: TrainingData, step: int
) -> None:
    """Following the advisor for step days earns exactly what the policy's
    validation evaluation earned over those days, and the benchmark is
    buy-and-hold BTC on the same days and costs.
    """
    env = CryptoAllocEnv.from_config(
        config,
        data.validation_features,
        data.validation_market,
        episode_length=len(data.validation_features) - 1,
        random_start=False,
    )
    rollout = rollout_policy(model, env, seed=config.seed)
    env.close()
    btc = buy_and_hold_btc(
        data.validation_market,
        pd.DatetimeIndex(data.validation_features.index[: step + 1]),
        fee_rate=config.fee_rate,
        slippage_model=config.slippage_model,
        slippage_bps=config.slippage_bps,
        slippage_window=config.slippage_window,
        fill_delay=config.fill_delay,
    )

    record = recommend(model, config, data, advice_dates(data)[step])

    assert record.track_record is not None
    assert record.track_record.days == step
    # The first return is earned at the first fill, the day after the
    # first decision.
    assert record.track_record.start == advice_dates(data)[1]
    assert record.track_record.advisor_return == pytest.approx(
        np.prod(1 + rollout.daily_returns[:step]) - 1
    )
    assert record.track_record.btc_return == pytest.approx(
        np.prod(1 + btc["portfolio_return"].to_numpy()) - 1
    )
    assert record.track_record.advisor_max_drawdown <= 0


def test_advice_uses_no_data_after_the_decision_day(
    model: PPO, config: ExperimentConfig, data: TrainingData
) -> None:
    """Replacing every later price and feature leaves the advice unchanged.

    This is the advisor's look-ahead test: the decision at day t's close may
    use nothing after that close.
    """
    step = 3
    day = advice_dates(data)[step]
    later = data.validation_market["timestamp"] > day
    market = data.validation_market.copy()
    for column in ("open", "high", "low", "close"):
        market.loc[later, column] *= 1.5
    market.loc[later, "volume"] *= 3.0
    features = data.validation_features.copy()
    features.iloc[step + 1 :] = 9.0
    changed = replace(
        data, validation_market=market, validation_features=features
    )

    assert recommend(model, config, changed, day) == recommend(
        model, config, data, day
    )


def test_occlusion_names_only_the_concept_the_policy_responds_to() -> None:
    """A policy that reads only ETH's volatility is explained by it alone."""
    groups = concept_groups(feature_columns())
    volatility = list(groups["ETH volatility"])

    def probabilities(rows: np.ndarray) -> np.ndarray:
        """Favour action 2 (ETH) more the higher the volatility entries."""
        score = 1 / (1 + np.exp(-rows[:, volatility].sum(axis=1)))
        rest = (1 - score) / 3
        return np.column_stack([rest, rest, score, rest])

    observation = np.zeros(OBSERVATION_SIZE)
    observation[volatility] = 1.0
    baseline = np.zeros(OBSERVATION_SIZE)

    importance = occlusion_importance(
        probabilities, observation, baseline, groups, action=2
    )

    assert importance["ETH volatility"] > 0
    assert all(
        value == 0
        for concept, value in importance.items()
        if concept != "ETH volatility"
    )


def test_occlusion_rejects_mismatched_vectors() -> None:
    """Observation and baseline must be finite vectors of one length."""
    groups = concept_groups(feature_columns())

    with pytest.raises(ValueError, match="matching vectors"):
        occlusion_importance(
            lambda rows: np.ones((len(rows), 4)) / 4,
            np.zeros(OBSERVATION_SIZE),
            np.zeros(OBSERVATION_SIZE - 1),
            groups,
            action=0,
        )


def test_an_unsupported_advice_is_low_confidence_with_no_reasons(
    model: PPO, config: ExperimentConfig, data: TrainingData
) -> None:
    """Reasons are exactly the concepts with positive importance, at most
    two and strongest first; none at all means low confidence.
    """
    for day in advice_dates(data):
        advice = recommend(model, config, data, day)
        supporting = sorted(
            (v for v in advice.importance.values() if v > 0), reverse=True
        )
        assert [r.importance for r in advice.reasons] == supporting[:2]
        assert advice.low_confidence == (not supporting)


def test_policy_probabilities_agree_with_the_policys_choice(
    model: PPO,
) -> None:
    """The likeliest action is the one SB3 takes deterministically."""
    rows = np.random.default_rng(1).normal(size=(5, OBSERVATION_SIZE))

    probabilities = policy_probabilities(model, rows)

    assert probabilities.shape == (5, 4)
    chosen = [int(model.predict(row, deterministic=True)[0]) for row in rows]
    assert chosen == probabilities.argmax(axis=1).tolist()


@pytest.mark.parametrize(
    ("distribution", "error"),
    [
        (torch.distributions.Normal(0.0, 1.0), TypeError),
        (torch.distributions.Categorical(probs=torch.ones(1, 3)), ValueError),
    ],
)
def test_policy_probabilities_reject_a_policy_that_is_not_four_way(
    distribution: torch.distributions.Distribution, error: type[Exception]
) -> None:
    """A continuous policy, or one over the wrong number of actions, fails."""
    policy = SimpleNamespace(
        get_distribution=lambda _tensor: SimpleNamespace(
            distribution=distribution
        )
    )
    stub = SimpleNamespace(device="cpu", policy=policy)

    with pytest.raises(error):
        policy_probabilities(stub, np.zeros(OBSERVATION_SIZE))  # type: ignore[arg-type]


def test_concepts_are_described_against_the_training_average() -> None:
    """Above zero (the training mean) reads as higher or stronger."""
    groups = concept_groups(feature_columns())
    observation = np.zeros(OBSERVATION_SIZE)
    observation[list(groups["BTC volatility"])] = 1.0
    observation[list(groups["ETH trading activity"])] = -1.0
    # ETH's trend is above average even though BTC's is not, so a text
    # that pooled the coins could describe the wrong one.
    observation[list(groups["ETH recent trend"])] = 1.0
    observation[list(groups["BTC recent trend"])] = -2.0
    holding = (0.0, 1.0, 0.0)

    def describe(concept: str) -> str:
        """Describe concept on the observation above."""
        return _describe(concept, observation, groups, holding)

    assert describe("BTC volatility") == (
        "BTC's volatility is higher than its training-period average"
    )
    assert describe("ETH trading activity") == (
        "ETH's trading volume is lower than its training-period average"
    )
    assert describe("ETH recent trend") == (
        "ETH's recent trend is stronger than its training-period average"
    )
    assert describe("BTC recent trend") == (
        "BTC's recent trend is weaker than its training-period average"
    )
    assert describe("current holding") == "you hold 100% BTC"


def test_formatted_advice_has_every_part_and_the_risk_warning() -> None:
    """Advice, contrast, probabilities, reasons, holding, record, warning."""
    text = format_advice(_advice())

    assert "Advice for 1 August 2019" in text
    assert "Recommendation: Hold cash rather than BTC." in text
    assert "cash 60% and BTC 20%" in text
    assert "close call" not in text
    assert "Why: mainly because BTC's volatility is higher" in text
    assert "; also because ETH's recent trend is weaker." in text
    assert "You currently hold 100% BTC." in text
    assert "from 17 May 2019 (77 days" in text
    assert "+7.5%, worst fall -23.3%" in text
    assert "+31.7%, worst fall -27.9%" in text
    assert text.endswith(RISK_WARNING)


def test_near_ties_and_unsupported_advice_are_flagged() -> None:
    """A gap under CLOSE_CALL_GAP is a close call; no reasons is LOW
    CONFIDENCE, and the first day says it has no record yet.
    """
    gap = CLOSE_CALL_GAP / 2
    text = format_advice(
        _advice(
            probabilities=(0.4 + gap, 0.4, 0.1, 0.1 - gap),
            reasons=(),
            importance={},
            low_confidence=True,
            track_record=None,
        )
    )

    assert "close call" in text
    assert "LOW CONFIDENCE" in text
    assert "Track record: none yet" in text


def test_the_script_prints_advice_and_json(
    model: PPO,
    config: ExperimentConfig,
    data: TrainingData,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path,
) -> None:
    """advise.py prints the formatted advice, or the same advice as JSON."""
    model_path = tmp_path / "final_policy.zip"
    model_path.write_bytes(b"")
    monkeypatch.setattr(advise, "load_config", lambda _path: config)
    monkeypatch.setattr(advise, "prepare_fold_data", lambda *_: data)
    monkeypatch.setattr(advise.PPO, "load", lambda *_a, **_k: model)
    day = advice_dates(data)[2].date().isoformat()

    advise.main(["--model", str(model_path), "--date", day])
    text = capsys.readouterr().out
    advise.main(["--model", str(model_path), "--date", day, "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert text.strip().endswith(RISK_WARNING)
    assert payload["date"] == day
    assert payload["track_record"]["days"] == 2
    assert len(payload["probabilities"]) == 4


def test_the_script_rejects_a_missing_model_and_a_sealed_date(
    model: PPO,
    config: ExperimentConfig,
    data: TrainingData,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path,
) -> None:
    """Both are usage errors (exit status 2) with a readable message."""
    with pytest.raises(SystemExit) as missing:
        advise.main(
            ["--model", str(tmp_path / "nope.zip"), "--date", "2019-07-15"]
        )
    assert missing.value.code == 2
    assert "model file does not exist" in capsys.readouterr().err

    model_path = tmp_path / "final_policy.zip"
    model_path.write_bytes(b"")
    monkeypatch.setattr(advise, "load_config", lambda _path: config)
    monkeypatch.setattr(advise, "prepare_fold_data", lambda *_: data)
    monkeypatch.setattr(advise.PPO, "load", lambda *_a, **_k: model)
    with pytest.raises(SystemExit) as sealed:
        advise.main(
            ["--model", str(model_path), "--date", str(date(2019, 9, 1))]
        )
    assert sealed.value.code == 2
    assert "sealed test period" in capsys.readouterr().err


def _observation_on(
    model: PPO, config: ExperimentConfig, data: TrainingData, step: int
) -> np.ndarray:
    """Return the observation at validation decision step, following the
    deterministic policy from the start, as the advisor does.
    """
    env = CryptoAllocEnv.from_config(
        config,
        data.validation_features,
        data.validation_market,
        episode_length=len(data.validation_features) - 1,
        random_start=False,
    )
    observation, _ = env.reset(seed=config.seed)
    for _ in range(step):
        action, _ = model.predict(observation, deterministic=True)
        observation, *_ = env.step(np.int64(np.asarray(action).item()))
    env.close()
    return observation
