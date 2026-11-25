"""Tests for build_ppo, which turns the hashed config into an SB3 PPO.

They check that every run-affecting setting is taken from the config, that
the seed and TensorBoard arguments behave, and that initial weights follow the
seed. A two-environment synthetic vector environment stands in for the real
training environment, because only the model's construction is under test.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

from advisor.env import CryptoAllocEnv
from advisor.training.model import build_ppo
from tests.test_train_ppo import _small_config, _synthetic_data


def _config():
    """A config whose PPO settings all differ from SB3's defaults.

    A setting that build_ppo ignored would then leave SB3's default and
    fail its assertion. Two environments keep the rollouts tiny.
    """
    config = _small_config()
    ppo = replace(
        config.ppo,
        learning_rate=1e-3,
        n_steps=2,
        batch_size=4,
        n_epochs=3,
        gamma=0.9,
        clip_range=0.3,
        ent_coef=0.05,
        n_envs=2,
        net_arch=(32, 16),
    )
    return replace(config, seed=11, ppo=ppo)


@pytest.fixture
def vector_env() -> Iterator[DummyVecEnv]:
    """Yield a vector environment with the config's two environments.

    It is built from the same config as the model, so shapes line up, and it
    is closed after the test.
    """
    config = _config()
    market, features = _synthetic_data()
    env = DummyVecEnv(
        [
            lambda: CryptoAllocEnv.from_config(config, features, market)
            for _ in range(config.ppo.n_envs)
        ]
    )
    yield env
    env.close()


def _layer_widths(network: nn.Sequential) -> list[int]:
    """Return the output width of each linear layer, skipping activations."""
    return [
        layer.out_features for layer in network if isinstance(layer, nn.Linear)
    ]


def test_build_ppo_takes_every_setting_from_the_config(
    vector_env: DummyVecEnv, tmp_path: Path
):
    """Hyperparameters, seed, device and network shape come from the config.

    They feed config_hash, so ignoring one would let two different runs
    share a hash.
    """
    config = _config()

    model = build_ppo(config, vector_env, tensorboard_log=tmp_path / "tb")

    assert model.learning_rate == 1e-3
    assert model.n_steps == 2
    assert model.batch_size == 4
    assert model.n_epochs == 3
    assert model.gamma == 0.9
    # SB3 stores clip_range as a schedule; progress 1.0 is its constant.
    assert model.clip_range(1.0) == 0.3
    assert model.ent_coef == 0.05
    assert model.seed == config.seed
    assert model.device.type == "cpu"
    assert model.tensorboard_log == str(tmp_path / "tb")
    extractor = model.policy.mlp_extractor
    assert _layer_widths(extractor.policy_net) == [32, 16]
    assert _layer_widths(extractor.value_net) == [32, 16]


def test_build_ppo_does_not_log_without_a_tensorboard_directory(
    vector_env: DummyVecEnv,
):
    """Without a TensorBoard directory the model does no TensorBoard logging.

    No default folder is written into the working directory.
    """
    assert build_ppo(_config(), vector_env).tensorboard_log is None


@pytest.mark.parametrize(("seed", "expected"), [(None, 11), (99, 99), (0, 0)])
def test_build_ppo_seed_argument_overrides_the_config_seed(
    vector_env: DummyVecEnv, seed: int | None, expected: int
):
    """An explicit seed overrides the config's; None keeps it.

    The cases are (argument, effective seed). Zero checks that a falsy seed is
    not mistaken for "not given". Diagnostics train several seeds from one
    config this way.
    """
    model = build_ppo(_config(), vector_env, seed=seed)

    assert model.seed == expected


def test_build_ppo_initial_weights_follow_the_seed(vector_env: DummyVecEnv):
    """The same seed gives identical initial weights and another seed differs.

    Seeded construction is what lets a run be repeated from its config.
    """

    def weights(seed: int) -> torch.Tensor:
        """Flatten all policy parameters of a new model into one vector."""
        model = build_ppo(_config(), vector_env, seed=seed)
        return torch.cat(
            [parameter.flatten() for parameter in model.policy.parameters()]
        )

    torch.testing.assert_close(weights(5), weights(5), atol=0, rtol=0)
    assert not torch.equal(weights(5), weights(6))
