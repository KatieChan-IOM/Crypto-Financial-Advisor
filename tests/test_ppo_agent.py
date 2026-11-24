from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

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
from advisor.crosscheck.ppo import _flatten_env_major
from advisor.reproducibility import seed_everything
from scripts.ppo_crosscheck import (
    _check_agreement,
    _evaluate_run,
    _matches_sb3,
    _summarize,
)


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


def _rollout() -> Rollout:
    """Four steps of one environment, ending in a terminal state."""
    return Rollout(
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


def _gae_inputs(**overrides: object) -> dict[str, object]:
    inputs: dict[str, object] = {
        "rewards": np.zeros(3),
        "values": np.zeros(3),
        "next_values": np.zeros(3),
        "terminated": np.zeros(3, dtype=bool),
        "truncated": np.zeros(3, dtype=bool),
        "gamma": 0.9,
    }
    return {**inputs, **overrides}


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
    rollout = _rollout()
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


def _agreement_summary(
    signal_sharpes: tuple[float | None, float | None] = (0.25, 0.75),
    noise_sharpes: tuple[float | None, float | None] = (0.5, -0.5),
    noise_gaps: tuple[float | None, float | None] = (1.0, 1.5),
) -> dict:
    """Scenario medians that sit exactly on the criterion's tolerances."""
    return {
        "planted_signal": {
            "sb3": {
                "median_oos_sharpe": signal_sharpes[0],
                "median_train_minus_oos_gap": 1.0,
            },
            "scratch": {
                "median_oos_sharpe": signal_sharpes[1],
                "median_train_minus_oos_gap": 1.5,
            },
        },
        "pure_noise": {
            "sb3": {
                "median_oos_sharpe": noise_sharpes[0],
                "median_train_minus_oos_gap": noise_gaps[0],
            },
            "scratch": {
                "median_oos_sharpe": noise_sharpes[1],
                "median_train_minus_oos_gap": noise_gaps[1],
            },
        },
    }


def test_predeclared_agreement_criterion_uses_inclusive_tolerances() -> None:
    assert _check_agreement(_agreement_summary()) == {
        "planted_signal": True,
        "pure_noise": True,
        "overall": True,
    }


@pytest.mark.parametrize(
    ("changes", "signal_agrees", "noise_agrees"),
    [
        ({"signal_sharpes": (0.0, 0.5)}, False, True),
        ({"signal_sharpes": (0.25, 0.76)}, False, True),
        ({"signal_sharpes": (None, 0.5)}, False, True),
        ({"noise_sharpes": (0.51, 0.0)}, True, False),
        ({"noise_gaps": (1.0, 1.51)}, True, False),
        ({"noise_gaps": (None, 1.5)}, True, False),
    ],
)
def test_agreement_criterion_fails_each_scenario_independently(
    changes: dict, signal_agrees: bool, noise_agrees: bool
) -> None:
    assert _check_agreement(_agreement_summary(**changes)) == {
        "planted_signal": signal_agrees,
        "pure_noise": noise_agrees,
        "overall": False,
    }


@pytest.mark.parametrize(
    ("sharpes", "expected"),
    [
        (
            [2.0, 0.5, None, 1.5],
            {
                "oos_sharpes": [0.5, 1.5],
                "median_oos_sharpe": 1.0,
                "median_train_minus_oos_gap": 1.0,
            },
        ),
        (
            [2.0, None, None, None],
            {
                "oos_sharpes": [],
                "median_oos_sharpe": None,
                "median_train_minus_oos_gap": None,
            },
        ),
        (
            [None, 0.5, 1.5, 2.5],
            {
                "oos_sharpes": [0.5, 1.5, 2.5],
                "median_oos_sharpe": 1.5,
                "median_train_minus_oos_gap": None,
            },
        ),
    ],
)
def test_evaluation_skips_undefined_sharpes_and_reports_the_gap(
    sharpes: list[float | None], expected: dict
) -> None:
    remaining = iter(sharpes)

    def evaluate(model, config, features, market):
        return {"sharpe": next(remaining)}

    segments = [("market", "raw features", "features", "scaler")] * 3

    result = _evaluate_run(
        SimpleNamespace(num_timesteps=128),
        None,
        "training features",
        "training market",
        segments,
        evaluate,
    )

    assert result == {
        "trained_timesteps": 128,
        "in_sample_sharpe": sharpes[0],
        **expected,
    }


def test_scenario_summary_takes_medians_over_defined_values_only() -> None:
    def run(scenario: str, sb3: tuple, scratch: tuple) -> dict:
        return {
            "scenario": scenario,
            "sb3": dict(
                zip(
                    ("median_oos_sharpe", "median_train_minus_oos_gap"),
                    sb3,
                    strict=True,
                )
            ),
            "scratch": dict(
                zip(
                    ("median_oos_sharpe", "median_train_minus_oos_gap"),
                    scratch,
                    strict=True,
                )
            ),
        }

    summary = _summarize(
        [
            run("planted_signal", (1.0, 2.0), (None, None)),
            run("planted_signal", (3.0, None), (None, None)),
            run("pure_noise", (0.0, 0.0), (0.5, 1.0)),
        ]
    )

    assert summary["planted_signal"]["sb3"] == {
        "median_oos_sharpe": 2.0,
        "median_train_minus_oos_gap": 2.0,
    }
    assert summary["planted_signal"]["scratch"] == {
        "median_oos_sharpe": None,
        "median_train_minus_oos_gap": None,
    }
    assert summary["pure_noise"]["scratch"] == {
        "median_oos_sharpe": 0.5,
        "median_train_minus_oos_gap": 1.0,
    }


def test_implementation_match_is_checked_per_seed() -> None:
    runs = [
        {"sb3": {"oos": [1.0, 2.0]}, "scratch": {"oos": [1.0, 2.0]}},
        {"sb3": {"oos": [0.0]}, "scratch": {"oos": [0.0]}},
    ]

    assert _matches_sb3(runs)
    runs[1]["scratch"] = {"oos": [0.1]}
    assert not _matches_sb3(runs)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"values": np.zeros(2)}, "matching non-empty shapes"),
        ({"truncated": np.zeros((3, 1), dtype=bool)}, "matching non-empty"),
        (
            {
                "rewards": np.float64(1.0),
                "values": np.float64(0.0),
                "next_values": np.float64(0.0),
                "terminated": np.bool_(False),
                "truncated": np.bool_(False),
            },
            "matching non-empty shapes",
        ),
        ({"rewards": np.array([0.0, np.nan, 0.0])}, "must be finite"),
        ({"next_values": np.array([0.0, 0.0, np.inf])}, "must be finite"),
        ({"gamma": 1.5}, "gamma and gae_lambda"),
        ({"gamma": float("nan")}, "gamma and gae_lambda"),
        ({"gae_lambda": -0.1}, "gamma and gae_lambda"),
    ],
)
def test_gae_rejects_invalid_inputs(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compute_gae(**_gae_inputs(**overrides))


def test_gae_treats_each_environment_column_independently() -> None:
    rng = np.random.default_rng(0)
    rewards, values, next_values = rng.normal(size=(3, 5, 2))
    terminated = np.zeros((5, 2), dtype=bool)
    truncated = np.zeros((5, 2), dtype=bool)
    terminated[2, 0] = True
    truncated[1, 1] = True

    advantages, returns = compute_gae(
        rewards, values, next_values, terminated, truncated, gamma=0.9
    )

    for column in range(2):
        expected = compute_gae(
            rewards[:, column],
            values[:, column],
            next_values[:, column],
            terminated[:, column],
            truncated[:, column],
            gamma=0.9,
        )
        np.testing.assert_allclose(advantages[:, column], expected[0])
        np.testing.assert_allclose(returns[:, column], expected[1])


@pytest.mark.parametrize(
    ("shapes", "clip_range", "message"),
    [
        (((2,), (3,), (2,)), 0.2, "must match"),
        (((2,), (2,), (3,)), 0.2, "must match"),
        (((2,), (2,), (2,)), 0.0, "clip_range must be positive"),
        (((2,), (2,), (2,)), float("nan"), "clip_range must be positive"),
        (((2,), (2,), (2,)), float("inf"), "clip_range must be positive"),
    ],
)
def test_clipped_loss_rejects_invalid_inputs(
    shapes: tuple, clip_range: float, message: str
) -> None:
    new, old, advantages = (torch.zeros(shape) for shape in shapes)

    with pytest.raises(ValueError, match=message):
        clipped_policy_loss(new, old, advantages, clip_range)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"observation_size": 0}, "observation and action sizes"),
        ({"action_count": 1}, "observation and action sizes"),
        ({"ent_coef": -0.1}, "ent_coef must be non-negative"),
        ({"ent_coef": float("nan")}, "ent_coef must be non-negative"),
        ({"seed": -1}, "seed must be between"),
    ],
)
def test_scratch_ppo_rejects_invalid_arguments(
    changes: dict, message: str
) -> None:
    arguments = {
        "observation_size": 15,
        "action_count": 4,
        "config": _config(),
        "ent_coef": 0.01,
        "seed": 5,
        **changes,
    }

    with pytest.raises(ValueError, match=message):
        PPOAgent(**arguments)


@pytest.mark.parametrize(
    ("environment_count", "total_timesteps", "message"),
    [
        (0, 4, "at least one environment"),
        (1, 0, "total_timesteps must be a positive integer"),
        (1, 4.0, "total_timesteps must be a positive integer"),
        (1, True, "total_timesteps must be a positive integer"),
    ],
)
def test_training_rejects_invalid_requests(
    environment_count: int, total_timesteps: object, message: str
) -> None:
    agent = PPOAgent(15, 4, _config(n_envs=1), ent_coef=0.01, seed=5)

    with pytest.raises(ValueError, match=message):
        agent.train(
            [TinyEnv() for _ in range(environment_count)], total_timesteps
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"observations": np.zeros((4, 15), np.float32)}, "invalid shape"),
        ({"observations": np.zeros((4, 1, 14), np.float32)}, "invalid shape"),
        ({"actions": np.zeros((3, 1), dtype=int)}, "matching shapes"),
        ({"rewards": np.zeros((4, 2), np.float32)}, "matching shapes"),
    ],
)
def test_update_rejects_inconsistent_rollouts(
    overrides: dict, message: str
) -> None:
    agent = PPOAgent(15, 4, _config(n_envs=1), ent_coef=0.01, seed=5)

    with pytest.raises(ValueError, match=message):
        agent.update(replace(_rollout(), **overrides))


@pytest.mark.parametrize(
    "observations",
    [
        np.zeros(15),
        np.zeros((1, 14)),
        np.full((1, 15), np.nan),
        np.full((1, 15), np.inf),
    ],
)
def test_agent_rejects_malformed_observations(
    observations: np.ndarray,
) -> None:
    agent = PPOAgent(15, 4, _config(n_envs=1), ent_coef=0.01, seed=5)

    with pytest.raises(ValueError, match="finite and correctly sized"):
        agent.act(observations, deterministic=True)


def test_rollouts_are_flattened_one_environment_after_another() -> None:
    steps_by_environment = np.array([[0, 10], [1, 11], [2, 12]])

    np.testing.assert_array_equal(
        _flatten_env_major(steps_by_environment), [0, 1, 2, 10, 11, 12]
    )
    assert _flatten_env_major(np.zeros((3, 2, 5))).shape == (6, 5)
    with pytest.raises(ValueError, match="time and environment axes"):
        _flatten_env_major(np.zeros(3))


def test_deterministic_prediction_takes_the_likeliest_action_only() -> None:
    agent = PPOAgent(15, 4, _config(n_envs=1), ent_coef=0.01, seed=5)
    reference = PPOAgent(15, 4, _config(n_envs=1), ent_coef=0.01, seed=5)
    observation = np.linspace(-1, 1, 15, dtype=np.float32)
    logits, _ = agent.policy(torch.as_tensor(observation).reshape(1, -1))

    action, recurrent_state = agent.predict(observation, deterministic=True)

    assert isinstance(action, np.int64)
    assert recurrent_state is None
    assert action == int(torch.argmax(logits))
    # Deterministic calls must leave the sampling stream untouched.
    sampled = [agent.predict(observation)[0] for _ in range(20)]
    expected = [reference.predict(observation)[0] for _ in range(20)]
    assert sampled == expected
