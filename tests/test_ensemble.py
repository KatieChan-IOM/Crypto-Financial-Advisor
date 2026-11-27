"""Tests for advisor.advice.ensemble, the seed ensemble H1 tests.

Stub policies with fixed probabilities make the averaging rule checkable by
hand; one test runs the ensemble through a real rollout so it fits the
ActionPolicy protocol the evaluation code uses.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from advisor.advice.ensemble import SeedEnsemble
from advisor.env import OBSERVATION_SIZE, CryptoAllocEnv
from advisor.eval.rollout import rollout_policy
from tests.test_train_ppo import _small_config, _synthetic_data


def _stub(probabilities: list[float], timesteps: int = 100) -> object:
    """Return a policy whose action probabilities never change."""
    probs = torch.tensor([probabilities], dtype=torch.float32)

    def distribution(tensor: torch.Tensor) -> SimpleNamespace:
        """Repeat the fixed probabilities for every observation row."""
        return SimpleNamespace(
            distribution=torch.distributions.Categorical(
                probs=probs.expand(tensor.shape[0], -1)
            )
        )

    return SimpleNamespace(
        device="cpu",
        num_timesteps=timesteps,
        policy=SimpleNamespace(get_distribution=distribution),
    )


def test_the_ensemble_takes_the_argmax_of_the_mean_probabilities() -> None:
    """Two seeds that each prefer a different action can agree on a third.

    Mean of (0.5, 0, 0, 0.5) and (0, 0.5, 0, 0.5) is (0.25, 0.25, 0, 0.5),
    so the ensemble picks action 3 although neither seed's top choice was
    unique to it, which a majority vote of top choices would miss.
    """
    ensemble = SeedEnsemble(
        [_stub([0.5, 0.0, 0.0, 0.5]), _stub([0.0, 0.5, 0.0, 0.5])]  # type: ignore[list-item]
    )

    np.testing.assert_allclose(
        ensemble.probabilities(np.zeros(OBSERVATION_SIZE))[0],
        [0.25, 0.25, 0.0, 0.5],
    )
    action, state = ensemble.predict(np.zeros(OBSERVATION_SIZE))
    assert int(action) == 3
    assert state is None


def test_ties_go_to_cash_and_timesteps_are_the_smallest() -> None:
    """An exact tie is broken towards the lowest index, cash."""
    ensemble = SeedEnsemble(
        [_stub([0.5, 0.5, 0, 0], 300), _stub([0.5, 0.5, 0, 0], 200)]  # type: ignore[list-item]
    )

    assert int(ensemble.predict(np.zeros(OBSERVATION_SIZE))[0]) == 0
    assert ensemble.num_timesteps == 200


def test_the_ensemble_needs_two_members_and_never_samples() -> None:
    """One member is not an ensemble; sampling is refused."""
    with pytest.raises(ValueError, match="at least two"):
        SeedEnsemble([_stub([1, 0, 0, 0])])  # type: ignore[list-item]
    ensemble = SeedEnsemble([_stub([1, 0, 0, 0]), _stub([1, 0, 0, 0])])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="deterministic"):
        ensemble.predict(np.zeros(OBSERVATION_SIZE), deterministic=False)


def test_the_ensemble_runs_through_a_rollout() -> None:
    """It fits the ActionPolicy protocol: a full episode always holds BTC."""
    config = _small_config()
    market, features = _synthetic_data()
    env = CryptoAllocEnv.from_config(
        config, features, market, random_start=False
    )
    ensemble = SeedEnsemble(
        [_stub([0.1, 0.6, 0.2, 0.1]), _stub([0.2, 0.5, 0.2, 0.1])]  # type: ignore[list-item]
    )

    rollout = rollout_policy(ensemble, env, seed=0)
    env.close()

    assert (rollout.actions == 1).all()
