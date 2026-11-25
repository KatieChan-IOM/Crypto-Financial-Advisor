"""Tests for the helpers in scripts.shap_smoke.

The script is a smoke test only: its SHAP values are never interpreted or
used to select a policy. Most tests exercise the pure helpers (feature
groups, group masks, action probabilities and the validation observations)
with the untrained SB3 model from the model fixture. Only the last test
needs the optional shap package, and it skips itself when that is missing.
"""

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
    """Yield an untrained SB3 PPO built from the small synthetic config.

    Training is unnecessary, as these tests check shapes and plumbing rather
    than what a policy has learned. The vector environment is closed after.
    """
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
    """A feature set other than the expected 12 is rejected.

    Otherwise the groups could quietly cover the wrong observation entries.
    """
    with pytest.raises(ValueError, match="12 market features"):
        feature_groups(feature_columns()[:-1])


def test_feature_groups_cover_all_observation_columns() -> None:
    """The four groups cover every observation entry exactly once.

    There are 8 trend entries (four horizons for two coins), 2 volatility,
    2 trading-activity and 3 holding weights (cash, BTC, ETH).
    """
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
    """A group switched on takes the observation's values, off the baseline's.

    The first mask row is all off and so equals the baseline; the second
    switches on only the trend and holding groups.
    """
    groups = feature_groups(feature_columns())
    # The "feature absent" state: market features at zero (the training mean)
    # and the portfolio in cash, whose weight is observation entry 12.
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
    """Masks, baselines and observations that do not fit are rejected.

    The cases are a non-binary mask, a mask with too few group columns, an
    observation whose length differs from the baseline's and a baseline
    containing NaN.
    """
    groups = feature_groups(feature_columns())

    with pytest.raises(ValueError, match=message):
        expand_group_mask(masks, baseline, observation, groups)


def test_expand_group_mask_leaves_its_inputs_unchanged() -> None:
    """Writing to the expanded array cannot change the baseline or observation.

    The result is a fresh copy, so one coalition cannot corrupt the inputs of
    the others.
    """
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
    """Action probabilities are valid distributions that agree with SB3's pick.

    Each of the six random observations gets four non-negative probabilities
    summing to 1, and the likeliest one is the action SB3 would take, so SHAP
    explains the probabilities that drive the policy.
    """
    observations = np.random.default_rng(0).normal(size=(6, OBSERVATION_SIZE))

    probabilities = action_probabilities(model, observations)

    assert probabilities.shape == (6, 4)
    assert (probabilities >= 0).all()
    # float32 probabilities sum to 1 only up to rounding.
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6)
    # SB3's deterministic action is the likeliest one.
    chosen = [
        int(model.predict(row, deterministic=True)[0]) for row in observations
    ]
    assert chosen == probabilities.argmax(axis=1).tolist()


def test_validation_observations_follow_one_deterministic_episode(
    model: PPO,
) -> None:
    """Five observations come from one deterministic episode, as copies.

    The episode starts in cash, and editing one returned row leaves the next
    unchanged, so rows do not share the environment's buffers.
    """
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
    """Exact KernelSHAP over four groups gives values of shape (1, 4, 4).

    That is one observation, four feature groups and four actions. The test
    is skipped when the optional shap package is not installed.
    """
    # Optional extra (pip install -e .[explain]): skip, do not fail.
    pytest.importorskip("shap")
    groups = feature_groups(feature_columns())
    baseline = np.zeros(OBSERVATION_SIZE)
    baseline[len(feature_columns())] = 1.0

    shape = explain_observation(
        model, np.ones(OBSERVATION_SIZE), baseline, groups
    )

    assert shape == (1, 4, 4)
