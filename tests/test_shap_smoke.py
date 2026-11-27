"""Tests for advisor.analysis.shap_smoke.

The script is a smoke test only: its Shapley values are never interpreted
or used to select a policy. Most tests exercise the pure helpers (group
masks and the validation observations) with the untrained SB3 model from
the model fixture; the concept groups and action probabilities it reuses
are tested in test_advice.py and the exact Shapley computation in
test_shapley.py. The KernelSHAP cross-check needs the optional shap
package and skips itself when that is missing.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.advice import concept_baseline, concept_groups
from advisor.analysis.shap_smoke import (
    expand_group_mask,
    explain_observation,
    kernel_shap_values,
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
    switches on only BTC's trend and the holding.
    """
    groups = concept_groups(feature_columns())
    # The "feature absent" state: market features at zero (the training mean)
    # and the portfolio in cash, whose weight is observation entry 12.
    baseline = np.zeros(15)
    baseline[12] = 1
    observation = np.arange(15, dtype=float) + 10
    masks = np.array([[0] * 7, [1, 0, 0, 0, 0, 0, 1]])

    expanded = expand_group_mask(masks, baseline, observation, groups)

    np.testing.assert_array_equal(expanded[0], baseline)
    on = list(groups["BTC recent trend"]) + list(groups["current holding"])
    np.testing.assert_array_equal(expanded[1, on], observation[on])
    off = [index for index in range(15) if index not in on]
    np.testing.assert_array_equal(expanded[1, off], baseline[off])


@pytest.mark.parametrize(
    ("masks", "baseline", "observation", "message"),
    [
        (
            np.array([[0, 0.5, 0, 0, 0, 0, 0]]),
            np.zeros(15),
            np.ones(15),
            "binary",
        ),
        (np.array([[0, 1, 0]]), np.zeros(15), np.ones(15), "binary column"),
        (np.ones((1, 7)), np.zeros(15), np.ones(14), "matching vectors"),
        (np.ones((1, 7)), np.full(15, np.nan), np.ones(15), "matching"),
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
        np.ones((1, 7)), baseline, observation, groups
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


def test_exact_values_have_one_row_per_group_and_add_up(model: PPO) -> None:
    """Exact grouped values are (7 groups, 4 actions) and sum to the change.

    Each action's values add up to its probability on the observation minus
    its probability with every group at the baseline (efficiency).
    """
    groups = concept_groups(feature_columns())
    baseline = concept_baseline()
    observation = np.ones(OBSERVATION_SIZE)

    values = explain_observation(model, observation, baseline, groups)

    assert values.shape == (7, 4)
    from advisor.advice import policy_probabilities

    change = (
        policy_probabilities(model, observation)[0]
        - policy_probabilities(model, baseline)[0]
    )
    np.testing.assert_allclose(values.sum(axis=0), change, atol=1e-6)


def test_exact_values_match_kernel_shap(model: PPO) -> None:
    """KernelSHAP over all coalitions gives the same values, to rounding.

    This is the cross-check that the hand-written computation is SHAP.
    Skipped when the optional shap package is not installed.
    """
    # Optional extra (pip install -e .[explain]): skip, do not fail.
    pytest.importorskip("shap")
    groups = concept_groups(feature_columns())
    baseline = concept_baseline()
    observation = np.random.default_rng(3).normal(size=OBSERVATION_SIZE)

    exact = explain_observation(model, observation, baseline, groups)
    kernel = kernel_shap_values(model, observation, baseline, groups)

    np.testing.assert_allclose(exact, kernel, atol=1e-5)


def test_smoke_report_explains_each_validation_day(model: PPO) -> None:
    """The report has one (7, 4) value shape per explained day.

    It names the seven concept groups, counts the 128 coalitions and says
    the values are not evidence. Runs without the optional shap package;
    with it, the KernelSHAP difference is reported and tiny.
    """
    market, features = _synthetic_data()

    report = run_shap_smoke(model, _small_config(), features, market)

    assert report["validation_days"] == 5
    assert report["shap_value_shapes"] == [[7, 4]] * 5
    assert report["coalitions_per_day"] == 128
    assert report["feature_groups"] == list(concept_groups(feature_columns()))
    assert "not interpreted" in report["notice"]
    if "kernel_shap_max_abs_difference" in report:
        assert report["kernel_shap_max_abs_difference"] < 1e-5


def test_non_finite_values_are_refused(model: PPO, monkeypatch) -> None:
    """A computation that returns NaN is an error, not a smoke-test pass."""
    from advisor.analysis import shap_smoke

    monkeypatch.setattr(
        shap_smoke,
        "group_shapley_values",
        lambda *_args: (np.full((7, 4), np.nan), np.zeros(4)),
    )

    with pytest.raises(ValueError, match="unexpected Shapley values"):
        explain_observation(
            model,
            np.ones(OBSERVATION_SIZE),
            concept_baseline(),
            concept_groups(feature_columns()),
        )


def test_kernel_shap_output_is_stacked_per_action_in_every_layout() -> None:
    """Old shap returns one array per action, new shap one array; a single
    output may drop the action axis. All become (rows, groups, actions).
    """
    from advisor.analysis.shap_smoke import _stack_per_action

    per_action = [np.zeros((1, 7)), np.ones((1, 7))]
    assert _stack_per_action(per_action).shape == (1, 7, 2)
    assert _stack_per_action(np.zeros((1, 7, 4))).shape == (1, 7, 4)
    assert _stack_per_action(np.zeros((1, 7))).shape == (1, 7, 1)
