from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.env import OBSERVATION_SIZE, CryptoAllocEnv
from advisor.features.engineering import feature_columns
from advisor.training.model import build_ppo
from scripts.shap_smoke import (
    action_probabilities,
    expand_group_mask,
    explain_observation,
    feature_groups,
    validation_observations,
)
from tests.test_train_ppo import _small_config, _synthetic_data


@pytest.fixture
def model() -> Iterator[PPO]:
    config = _small_config()
    market, features = _synthetic_data()
    env = DummyVecEnv(
        [
            lambda: CryptoAllocEnv.from_config(config, features, market)
            for _ in range(config.ppo.n_envs)
        ]
    )
    yield build_ppo(config, env)
    env.close()


def test_feature_groups_reject_a_changed_feature_set() -> None:
    with pytest.raises(ValueError, match="12 market features"):
        feature_groups(feature_columns()[:-1])


def test_feature_groups_cover_all_observation_columns() -> None:
    groups = feature_groups(feature_columns())

    assert list(groups) == [
        "recent trend",
        "volatility",
        "trading activity",
        "current holding",
    ]
    assert [len(indices) for indices in groups.values()] == [8, 2, 2, 3]
    grouped_indices = sorted(
        index for indices in groups.values() for index in indices
    )
    assert grouped_indices == list(range(15))


def test_expand_group_mask_selects_whole_feature_groups() -> None:
    groups = feature_groups(feature_columns())
    baseline = np.zeros(15)
    baseline[12] = 1
    observation = np.arange(15, dtype=float) + 10
    masks = np.array([[0, 0, 0, 0], [1, 0, 0, 1]])

    expanded = expand_group_mask(masks, baseline, observation, groups)

    np.testing.assert_array_equal(expanded[0], baseline)
    trend = list(groups["recent trend"])
    holdings = list(groups["current holding"])
    np.testing.assert_array_equal(
        expanded[1, trend + holdings], observation[trend + holdings]
    )
    volatility = list(groups["volatility"])
    activity = list(groups["trading activity"])
    np.testing.assert_array_equal(
        expanded[1, volatility + activity],
        baseline[volatility + activity],
    )


@pytest.mark.parametrize(
    ("masks", "baseline", "observation", "message"),
    [
        (np.array([[0, 0.5, 0, 0]]), np.zeros(15), np.ones(15), "binary"),
        (np.array([[0, 1, 0]]), np.zeros(15), np.ones(15), "binary column"),
        (np.ones((1, 4)), np.zeros(15), np.ones(14), "matching vectors"),
        (np.ones((1, 4)), np.full(15, np.nan), np.ones(15), "matching"),
    ],
)
def test_expand_group_mask_rejects_invalid_inputs(
    masks: np.ndarray,
    baseline: np.ndarray,
    observation: np.ndarray,
    message: str,
) -> None:
    groups = feature_groups(feature_columns())

    with pytest.raises(ValueError, match=message):
        expand_group_mask(masks, baseline, observation, groups)


def test_expand_group_mask_leaves_its_inputs_unchanged() -> None:
    groups = feature_groups(feature_columns())
    baseline = np.zeros(15)
    observation = np.arange(15, dtype=float)

    expanded = expand_group_mask(
        np.ones((1, 4)), baseline, observation, groups
    )
    expanded[:] = -1

    np.testing.assert_array_equal(baseline, np.zeros(15))
    np.testing.assert_array_equal(observation, np.arange(15, dtype=float))


def test_action_probabilities_are_a_distribution_over_the_actions(
    model: PPO,
) -> None:
    observations = np.random.default_rng(0).normal(size=(6, OBSERVATION_SIZE))

    probabilities = action_probabilities(model, observations)

    assert probabilities.shape == (6, 4)
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6)
    # SB3's deterministic action is the likeliest one.
    chosen = [
        int(model.predict(row, deterministic=True)[0]) for row in observations
    ]
    assert chosen == probabilities.argmax(axis=1).tolist()


def test_validation_observations_follow_one_deterministic_episode(
    model: PPO,
) -> None:
    market, features = _synthetic_data()

    observations = validation_observations(
        model, _small_config(), features, market
    )

    assert len(observations) == 5
    assert all(row.shape == (OBSERVATION_SIZE,) for row in observations)
    # The episode starts in cash: the weights are [cash, BTC, ETH].
    np.testing.assert_array_equal(observations[0][-3:], [1.0, 0.0, 0.0])
    observations[0][:] = 99.0
    assert (observations[1] != 99.0).all()


def test_exact_kernel_shap_returns_values_per_group_and_action(
    model: PPO,
) -> None:
    pytest.importorskip("shap")
    groups = feature_groups(feature_columns())
    baseline = np.zeros(OBSERVATION_SIZE)
    baseline[len(feature_columns())] = 1.0

    shape = explain_observation(
        model, np.ones(OBSERVATION_SIZE), baseline, groups
    )

    assert shape == (1, 4, 4)
