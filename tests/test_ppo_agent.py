"""Tests for the scratch PPO in advisor.crosscheck and its cross-check.

The scratch PPO only checks that SB3 is correct; SB3 produces every reported
result. So its one-rollout update is compared with SB3's within 1e-6, and GAE
and the clipped loss are checked against hand-worked examples. The remaining
tests cover input validation and the reporting in
advisor.analysis.ppo_crosscheck (per-seed evaluation, medians and the
predeclared agreement criterion).
TinyEnv, _config and _rollout build the minimal inputs.
"""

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

from advisor.analysis.ppo_crosscheck import (
    check_agreement,
    evaluate_run,
    matches_sb3,
    summarize,
)
from advisor.config import PPOConfig
from advisor.crosscheck import (
    PPOAgent,
    Rollout,
    clipped_policy_loss,
    compute_gae,
)
from advisor.crosscheck.ppo import _flatten_env_major
from advisor.reproducibility import seed_everything


class TinyEnv(gym.Env[np.ndarray, np.int64]):
    """Minimal environment standing in for CryptoAllocEnv.

    It has the same shapes (15 observation values, four actions), so SB3 and
    the scratch PPO can both train on it, but no market. The observation is
    offset plus a step counter, the reward depends only on the action and
    the episode is truncated, never terminated, at step 3, so a short rollout
    crosses time-limit truncations and resets.
    """

    def __init__(self, offset: float = 0.0) -> None:
        """Create the environment; offset shifts every observation."""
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
        """Start a new episode and return the all-offset observation."""
        super().reset(seed=seed)
        self.steps = 0
        return np.full(15, self.offset, dtype=np.float32), {}

    def step(
        self, action: np.int64
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Advance one step; the reward depends only on the action.

        The observation rises by 0.1 per step. Higher actions pay more, from
        -0.15 for action 0 to +0.15 for action 3, so there is something to
        learn. The third step truncates the episode.
        """
        self.steps += 1
        action_index = int(np.asarray(action).item())
        observation = np.full(
            15, self.offset + self.steps / 10, dtype=np.float32
        )
        reward = (action_index - 1.5) / 10
        return observation, reward, False, self.steps == 3, {}


def _config(n_envs: int = 4) -> PPOConfig:
    """Return PPO settings for a 4 * n_envs-step rollout in one epoch.

    The values are the proto's, shrunk to n_steps 4, a batch of 4 and one
    epoch. net_arch is the 64-64 network the scratch PPO supports.
    """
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
    """Four steps of one environment, ending in a terminal state.

    The contents are arbitrary but valid: each of the four actions appears
    once, and the zero old log-probabilities and values need no policy.
    """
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
    """Valid compute_gae arguments for three steps, with overrides.

    gae_lambda is left out so its default applies. Each rejection test
    changes one entry to be invalid.
    """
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
    """A time-limit truncation bootstraps from the next state's value.

    A terminal step would not. Treating a truncation as the end of the game
    would discard value the agent could still have collected.
    """
    advantages, returns = compute_gae(
        rewards=np.array([1.0]),
        values=np.array([0.5]),
        next_values=np.array([2.0]),
        terminated=np.array([False]),
        truncated=np.array([True]),
        gamma=0.9,
        gae_lambda=0.95,
    )

    # delta = 1 + 0.9 * 2.0 - 0.5 = 2.3 for the only step, and the return is
    # the advantage plus the value, 2.3 + 0.5.
    np.testing.assert_allclose(advantages, [2.3])
    np.testing.assert_allclose(returns, [2.8])


def test_gae_matches_hand_worked_terminal_example() -> None:
    """GAE matches a hand-worked two-step episode ending in a terminal state.

    With gamma and gae_lambda both 1, the advantages are plain sums of
    temporal-difference errors, which is easy to verify by hand.
    """
    advantages, returns = compute_gae(
        rewards=np.array([1.0, 2.0]),
        values=np.array([0.5, 0.25]),
        next_values=np.array([0.25, 0.0]),
        terminated=np.array([False, True]),
        truncated=np.array([False, False]),
        gamma=1.0,
        gae_lambda=1.0,
    )

    # Last step (terminal, nothing bootstrapped): delta = 2 - 0.25 = 1.75.
    # First step: delta = 1 + 0.25 - 0.5 = 0.75, so its advantage is
    # 0.75 + 1.75 = 2.5. Returns are advantage plus value: 3.0 and 2.0.
    np.testing.assert_allclose(advantages, [2.5, 1.75])
    np.testing.assert_allclose(returns, [3.0, 2.0])


def test_clipped_policy_loss_matches_hand_worked_example() -> None:
    """The clipped surrogate loss matches a hand-worked two-sample example.

    One ratio is clipped from above and one from below, covering both sides
    of PPO's min between the raw and the clipped objective.
    """
    loss = clipped_policy_loss(
        new_log_probabilities=torch.log(torch.tensor([1.5, 0.5])),
        old_log_probabilities=torch.zeros(2),
        advantages=torch.tensor([1.0, -1.0]),
        clip_range=0.2,
    )

    # Ratios 1.5 and 0.5 clip to [0.8, 1.2]. Advantage +1: min(1.5, 1.2) =
    # 1.2. Advantage -1: min(-0.5, -0.8) = -0.8. The loss is the negated
    # mean, -(1.2 - 0.8) / 2 = -0.2. The tolerance covers float32 rounding in
    # the log and exp round trip.
    torch.testing.assert_close(loss, torch.tensor(-0.2), atol=1e-6, rtol=0)


def test_same_seed_and_rollout_produce_identical_update() -> None:
    """Two agents with one seed and rollout update identically, bit for bit.

    The comparison with SB3 only means something if the scratch PPO is itself
    deterministic, so the tolerances here are zero.
    """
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
    """Training one full rollout reports exactly the steps it ran.

    One environment with n_steps 4 makes a budget of 4 a single rollout,
    so train and num_timesteps both say 4.
    """
    agent = PPOAgent(15, 4, _config(n_envs=1), ent_coef=0.01, seed=5)

    trained_steps = agent.train([TinyEnv()], total_timesteps=4)

    assert trained_steps == 4
    assert agent.num_timesteps == 4


def test_scratch_ppo_rejects_a_setup_that_differs_from_its_config() -> None:
    """A network or environment count the config does not describe is refused.

    The scratch PPO supports only the 64-64 network, and train needs
    exactly n_envs environments, so it cannot silently stop matching SB3.
    """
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
    """One rollout of scratch PPO training matches SB3's parameters to 1e-6.

    From the same seed, environments and settings, every policy and value
    parameter agrees after the first update. This is the cross-check's
    correctness claim, and it lets the scratch PPO vouch for SB3's algorithm.
    """
    config = _config()
    seed = 23
    # Offsets differ per environment (the default argument binds index
    # for each factory), and each truncates every third step, so the 4-step
    # rollouts cross an episode boundary.
    sb3_env = DummyVecEnv(
        [lambda index=index: TinyEnv(index / 10) for index in range(4)]
    )
    # Seeding before each build gives both learners the same initial weights
    # and the same sampling stream.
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

    # SB3 and the scratch network name the same layers differently, so each
    # pair is one SB3 layer group and its scratch counterpart.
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
            # Absolute 1e-6: both are float32 and differ only by rounding.
            torch.testing.assert_close(
                sb3_parameter, scratch_parameter, atol=1e-6, rtol=0
            )


def _agreement_summary(
    signal_sharpes: tuple[float | None, float | None] = (0.25, 0.75),
    noise_sharpes: tuple[float | None, float | None] = (0.5, -0.5),
    noise_gaps: tuple[float | None, float | None] = (1.0, 1.5),
) -> dict:
    """Scenario medians that sit exactly on the criterion's tolerances.

    By default the signal Sharpes differ by 0.5, the noise Sharpes are at
    plus and minus 0.5 and the noise gaps differ by 0.5, each at its inclusive
    limit. The values are exact in binary, so the equality has no rounding
    error. Each argument is an (SB3, scratch) pair to break one statistic.
    """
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
    """Values exactly on the tolerance still count as agreement.

    The criterion was fixed before any result existed, so its boundary
    (<= against SHARPE_TOLERANCE) is pinned rather than left to drift.
    """
    assert check_agreement(_agreement_summary()) == {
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
    """Breaking one statistic fails only its scenario and the overall verdict.

    Each case moves one value just past its limit, or makes it undefined,
    and gives the expected verdict for the planted-signal and pure-noise
    scenarios. A signal Sharpe of exactly 0 fails, as it must be positive.
    """
    assert check_agreement(_agreement_summary(**changes)) == {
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
    """Undefined Sharpes are skipped and the in-sample-minus-OOS gap reported.

    Each case lists the Sharpes the evaluator returns (in sample first, then
    three out-of-sample segments) and the expected out-of-sample statistics:
    one OOS value undefined, all of them undefined, or the in-sample one.
    """
    remaining = iter(sharpes)

    def evaluate(model, config, features, market):
        """Return the next scripted Sharpe, ignoring the model and data."""
        return {"sharpe": next(remaining)}

    # Placeholders with the real four-part shape; the stub ignores them.
    segments = [("market", "raw features", "features", "scaler")] * 3

    result = evaluate_run(
        # Only num_timesteps is read from the model.
        SimpleNamespace(num_timesteps=128),
        None,
        ("training market", "raw features", "training features", "scaler"),
        segments,
        evaluate,
    )

    assert result == {
        "trained_timesteps": 128,
        "in_sample_sharpe": sharpes[0],
        **expected,
    }


def test_scenario_summary_takes_medians_over_defined_values_only() -> None:
    """Scenario medians use the defined values of each learner only.

    A seed with an undefined statistic is left out rather than counted as 0,
    and a learner with no defined value at all gets None.
    """

    def run(scenario: str, sb3: tuple, scratch: tuple) -> dict:
        """Build a per-seed result with the two fields summarize reads."""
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

    summary = summarize(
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
    """The scratch PPO must equal SB3 exactly on every seed, not on average.

    A single differing seed is enough to report no match, which exposes
    numerical drift that the looser agreement criterion would tolerate.
    """
    runs = [
        {"sb3": {"oos": [1.0, 2.0]}, "scratch": {"oos": [1.0, 2.0]}},
        {"sb3": {"oos": [0.0]}, "scratch": {"oos": [0.0]}},
    ]

    assert matches_sb3(runs)
    runs[1]["scratch"] = {"oos": [0.1]}
    assert not matches_sb3(runs)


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
    """Malformed GAE inputs are rejected with an explanatory error.

    The cases override one entry of a valid input: mismatched, empty or 0-d
    arrays, non-finite values, and a gamma or gae_lambda outside the
    range 0 to 1 or NaN.
    """
    with pytest.raises(ValueError, match=message):
        compute_gae(**_gae_inputs(**overrides))


def test_gae_treats_each_environment_column_independently() -> None:
    """Each environment's column is processed on its own.

    An episode end in one column must not leak into another, or an
    environment's advantages would depend on its neighbours. Every column is
    compared with the same data run as a one-dimensional problem.
    """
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
    """Mismatched tensors and a non-positive or non-finite clip range raise.

    shapes gives the shapes of the new log-probabilities, the old ones
    and the advantages, in that order.
    """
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
    """Invalid constructor arguments are rejected.

    Each case changes one argument of a valid set: an empty observation, fewer
    than two actions, a negative or NaN entropy coefficient or a bad seed.
    """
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
    """train rejects no environments or a non-positive-integer budget.

    The cases are the number of environments and total_timesteps. A float
    and a bool are refused although both look like numbers.
    """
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
    """update rejects rollouts whose arrays do not line up.

    Each case overrides one field of a valid rollout: observations of the
    wrong rank or width, or actions and rewards with another step or
    environment count.
    """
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
    """act rejects observations that are not finite, 2-D and 15 wide.

    The cases are a 1-D array, the wrong width, NaN and infinity; a bad value
    must not reach the network and quietly yield NaN probabilities.
    """
    agent = PPOAgent(15, 4, _config(n_envs=1), ent_coef=0.01, seed=5)

    with pytest.raises(ValueError, match="finite and correctly sized"):
        agent.act(observations, deterministic=True)


def test_rollouts_are_flattened_one_environment_after_another() -> None:
    """Rollouts flatten environment by environment, as SB3 stores them.

    SB3's minibatch permutation indexes the data in that order, so the
    scratch PPO must match it to draw the same minibatches from one seed.
    """
    steps_by_environment = np.array([[0, 10], [1, 11], [2, 12]])

    np.testing.assert_array_equal(
        _flatten_env_major(steps_by_environment), [0, 1, 2, 10, 11, 12]
    )
    assert _flatten_env_major(np.zeros((3, 2, 5))).shape == (6, 5)
    with pytest.raises(ValueError, match="time and environment axes"):
        _flatten_env_major(np.zeros(3))


def test_deterministic_prediction_takes_the_likeliest_action_only() -> None:
    """Deterministic predict returns the likeliest action, unsampled.

    It draws no random numbers and follows SB3's signature (an np.int64
    and None), so evaluating the policy cannot shift the sampling stream
    of a training run.
    """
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
