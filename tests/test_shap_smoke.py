"""Tests for advisor.analysis.shap_smoke.

The script is a smoke test only: its SHAP values are never interpreted or
used to select a policy. Most tests exercise the pure helpers (group masks
and the validation observations) with the untrained SB3 model from the
model fixture; the concept groups and action probabilities it reuses are
tested in test_advice.py. Only the last test
needs the optional shap package, and it skips itself when that is missing.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.advice import concept_groups
from advisor.analysis.shap_smoke import (
    expand_group_mask,
    explain_observation,
    run_shap_smoke,
    validation_observations,
)
from advisor.env import OBSERVATION_SIZE, CryptoAllocEnv
from advisor.features.engineering import feature_columns
from advisor.training.model import build_ppo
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


def test_expand_group_mask_selects_whole_feature_groups() -> None:
    """A group switched on takes the observation's values, off the baseline's.

    The first mask row is all off and so equals the baseline; the second
    switches on only the trend and holding groups.
    """
    groups = concept_groups(feature_columns())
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
    groups = concept_groups(feature_columns())

    with pytest.raises(ValueError, match=message):
        expand_group_mask(masks, baseline, observation, groups)


def test_expand_group_mask_leaves_its_inputs_unchanged() -> None:
    """Writing to the expanded array cannot change the baseline or observation.

    The result is a fresh copy, so one coalition cannot corrupt the inputs of
    the others.
    """
    groups = concept_groups(feature_columns())
    baseline = np.zeros(15)
    observation = np.arange(15, dtype=float)

    expanded = expand_group_mask(
        np.ones((1, 4)), baseline, observation, groups
    )
    expanded[:] = -1

    np.testing.assert_array_equal(baseline, np.zeros(15))
    np.testing.assert_array_equal(observation, np.arange(15, dtype=float))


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
    groups = concept_groups(feature_columns())
    baseline = np.zeros(OBSERVATION_SIZE)
    baseline[len(feature_columns())] = 1.0

    shape = explain_observation(
        model, np.ones(OBSERVATION_SIZE), baseline, groups
    )

    assert shape == (1, 4, 4)


def test_smoke_report_explains_each_validation_day(model: PPO) -> None:
    """The report has one (1, 4, 4) value shape per explained day.

    It names the four concept groups and says the values are not evidence.
    Skipped when the optional shap package is not installed.
    """
    pytest.importorskip("shap")
    market, features = _synthetic_data()

    report = run_shap_smoke(model, _small_config(), features, market)

    assert report["validation_days"] == 5
    assert report["shap_value_shapes"] == [[1, 4, 4]] * 5
    assert report["feature_groups"] == list(concept_groups(feature_columns()))
    assert "not interpreted" in report["notice"]
