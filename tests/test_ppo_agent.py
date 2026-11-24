from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from advisor.config import PPOConfig
from advisor.crosscheck import (
    PPOAgent,
    Rollout,
    clipped_policy_loss,
    compute_gae,
)
from advisor.reproducibility import seed_everything
from scripts.ppo_crosscheck import _check_agreement, _matches_sb3


class TinyEnv(gym.Env[np.ndarray, np.int64]):
    def __init__(self, offset: float = 0.0) -> None:
        super().__init__()
        self.offset = offset
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.steps = 0
        return np.full(15, self.offset, dtype=np.float32), {}

    def step(
        self, action: np.int64
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.steps += 1
        action_index = int(np.asarray(action).item())
        observation = np.full(
            15, self.offset + self.steps / 10, dtype=np.float32
        )
        reward = (action_index - 1.5) / 10
        return observation, reward, False, self.steps == 3, {}


def _config(n_envs: int = 4) -> PPOConfig:
    return PPOConfig(
        learning_rate=3e-4,
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        gamma=0.99,
        clip_range=0.2,
        ent_coef=0.01,
        n_envs=n_envs,
        net_arch=(64, 64),
    )


def test_gae_bootstraps_time_limit_truncation() -> None:
    advantages, returns = compute_gae(
        rewards=np.array([1.0]),
        values=np.array([0.5]),
        next_values=np.array([2.0]),
        terminated=np.array([False]),
        truncated=np.array([True]),
        gamma=0.9,
        gae_lambda=0.95,
    )

    np.testing.assert_allclose(advantages, [2.3])
    np.testing.assert_allclose(returns, [2.8])


def test_gae_matches_hand_worked_terminal_example() -> None:
    advantages, returns = compute_gae(
        rewards=np.array([1.0, 2.0]),
        values=np.array([0.5, 0.25]),
        next_values=np.array([0.25, 0.0]),
        terminated=np.array([False, True]),
        truncated=np.array([False, False]),
        gamma=1.0,
        gae_lambda=1.0,
    )

    np.testing.assert_allclose(advantages, [2.5, 1.75])
    np.testing.assert_allclose(returns, [3.0, 2.0])


def test_clipped_policy_loss_matches_hand_worked_example() -> None:
    loss = clipped_policy_loss(
        new_log_probabilities=torch.log(torch.tensor([1.5, 0.5])),
        old_log_probabilities=torch.zeros(2),
        advantages=torch.tensor([1.0, -1.0]),
        clip_range=0.2,
    )

    torch.testing.assert_close(loss, torch.tensor(-0.2), atol=1e-6, rtol=0)


def test_same_seed_and_rollout_produce_identical_update() -> None:
    rollout = Rollout(
        observations=np.arange(4 * 15, dtype=np.float32).reshape(4, 1, 15)
        / 60,
        actions=np.array([[0], [1], [2], [3]]),
        old_log_probabilities=np.zeros((4, 1), dtype=np.float32),
        values=np.zeros((4, 1), dtype=np.float32),
        rewards=np.array([[0.1], [0.2], [-0.1], [0.3]], dtype=np.float32),
        next_values=np.zeros((4, 1), dtype=np.float32),
        terminated=np.array([[False], [False], [False], [True]]),
        truncated=np.zeros((4, 1), dtype=bool),
    )
    first = PPOAgent(15, 4, _config(), ent_coef=0.01, seed=23)
    second = PPOAgent(15, 4, _config(), ent_coef=0.01, seed=23)

    first_metrics = first.update(rollout)
    second_metrics = second.update(rollout)

    assert first_metrics == second_metrics
    for first_parameter, second_parameter in zip(
        first.policy.parameters(), second.policy.parameters(), strict=True
    ):
        torch.testing.assert_close(
            first_parameter, second_parameter, atol=0, rtol=0
        )


def test_training_completes_one_rollout() -> None:
    agent = PPOAgent(15, 4, _config(n_envs=1), ent_coef=0.01, seed=5)

    trained_steps = agent.train([TinyEnv()], total_timesteps=4)

    assert trained_steps == 4
    assert agent.num_timesteps == 4


def test_scratch_ppo_rejects_a_setup_that_differs_from_its_config() -> None:
    with pytest.raises(ValueError, match="supports only"):
        PPOAgent(
            15,
            4,
            replace(_config(), net_arch=(32, 32)),
            ent_coef=0.01,
            seed=5,
        )
    agent = PPOAgent(15, 4, _config(n_envs=2), ent_coef=0.01, seed=5)
    with pytest.raises(ValueError, match="expected 2 environments"):
        agent.train([TinyEnv()], total_timesteps=4)


def test_one_rollout_update_matches_sb3() -> None:
    config = _config()
    seed = 23
    sb3_env = DummyVecEnv(
        [lambda index=index: TinyEnv(index / 10) for index in range(4)]
    )
    seed_everything(seed)
    sb3 = PPO(
        "MlpPolicy",
        sb3_env,
        policy_kwargs={"net_arch": list(config.net_arch)},
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        gamma=config.gamma,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        seed=seed,
        device="cpu",
        verbose=0,
    )
    sb3.learn(total_timesteps=config.n_steps * 4)
    sb3_env.close()

    seed_everything(seed)
    scratch = PPOAgent(15, 4, config, ent_coef=config.ent_coef, seed=seed)
    scratch.train(
        [TinyEnv(index / 10) for index in range(4)],
        total_timesteps=config.n_steps * 4,
    )

    parameter_pairs = (
        (
            sb3.policy.mlp_extractor.policy_net.parameters(),
            scratch.policy.policy_net.parameters(),
        ),
        (
            sb3.policy.mlp_extractor.value_net.parameters(),
            scratch.policy.value_net.parameters(),
        ),
        (
            sb3.policy.action_net.parameters(),
            scratch.policy.action_net.parameters(),
        ),
        (
            sb3.policy.value_net.parameters(),
            scratch.policy.value_head.parameters(),
        ),
    )
    for sb3_parameters, scratch_parameters in parameter_pairs:
        for sb3_parameter, scratch_parameter in zip(
            sb3_parameters, scratch_parameters, strict=True
        ):
            torch.testing.assert_close(
                sb3_parameter, scratch_parameter, atol=1e-6, rtol=0
            )


def test_predeclared_agreement_criterion_uses_inclusive_tolerances() -> None:
    summary = {
        "planted_signal": {
            "sb3": {
                "median_oos_sharpe": 0.25,
                "median_train_minus_oos_gap": 1.0,
            },
            "scratch": {
                "median_oos_sharpe": 0.75,
                "median_train_minus_oos_gap": 1.5,
            },
        },
        "pure_noise": {
            "sb3": {
                "median_oos_sharpe": 0.5,
                "median_train_minus_oos_gap": 1.0,
            },
            "scratch": {
                "median_oos_sharpe": -0.5,
                "median_train_minus_oos_gap": 1.5,
            },
        },
    }

    assert _check_agreement(summary) == {
        "planted_signal": True,
        "pure_noise": True,
        "overall": True,
    }


def test_implementation_match_is_checked_per_seed() -> None:
    runs = [
        {"sb3": {"oos": [1.0, 2.0]}, "scratch": {"oos": [1.0, 2.0]}},
        {"sb3": {"oos": [0.0]}, "scratch": {"oos": [0.0]}},
    ]

    assert _matches_sb3(runs)
    runs[1]["scratch"] = {"oos": [0.1]}
    assert not _matches_sb3(runs)
