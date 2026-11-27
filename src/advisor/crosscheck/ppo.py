"""A small PPO implementation for the synthetic SB3 cross-check.

This scratch PPO exists only to check that Stable-Baselines3 behaves as PPO
should; every reported result still comes from SB3. It reproduces SB3's
MlpPolicy PPO for a discrete action space on CPU: separate 64-64 tanh
networks for the policy and the value, orthogonal initialisation, Adam with
eps=1e-5, gradient-norm clipping, GAE, per-minibatch advantage
normalisation and no value clipping or learning-rate schedule. Given the same
seed it follows SB3's random streams, so one rollout update matches SB3's.

Do not change the numerical details to improve them; their purpose is to stay
identical to SB3.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from advisor._validation import validate_seed
from advisor.config import PPOConfig

# SB3's defaults for the settings that are not part of PPOConfig.
GAE_LAMBDA = 0.95
VALUE_COEFFICIENT = 0.5
MAX_GRADIENT_NORM = 0.5
ADAM_EPSILON = 1e-5
HIDDEN_SIZES = (64, 64)


@dataclass(frozen=True)
class Rollout:
    """One batch of experience collected from several environments.

    Arrays are time-major, shape (n_steps, n_envs); observations add a
    feature axis. values are the critic's estimates when each action was
    chosen; next_values are its estimates of the state each step reached,
    taken before any reset, so a truncation can bootstrap from it.
    terminated and truncated flag an episode ending on that step.
    """

    observations: np.ndarray
    actions: np.ndarray
    old_log_probabilities: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    next_values: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray


@dataclass(frozen=True)
class _Samples:
    """A rollout flattened to one row per sample, ready for minibatches."""

    observations: torch.Tensor
    actions: torch.Tensor
    old_log_probabilities: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    gamma: float,
    gae_lambda: float = GAE_LAMBDA,
) -> tuple[np.ndarray, np.ndarray]:
    """Return GAE advantages and value targets, bootstrapping truncations.

    Inputs share one shape, time first. A step's TD error bootstraps from
    next_values unless the episode terminated, and the advantage trace is
    cut after any episode end (the next row is a fresh episode). A
    truncation still bootstraps: hitting the time limit is not a real end.

    Returns:
        The advantages and the targets (advantages + values).

    Raises:
        ValueError: For mismatched shapes, non-finite values, or gamma or
            gae_lambda outside [0, 1].
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    next_values = np.asarray(next_values, dtype=np.float64)
    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)
    if (
        rewards.ndim < 1
        or values.shape != rewards.shape
        or next_values.shape != rewards.shape
        or terminated.shape != rewards.shape
        or truncated.shape != rewards.shape
    ):
        raise ValueError("GAE inputs must have matching non-empty shapes")
    if (
        not np.isfinite(rewards).all()
        or not np.isfinite(values).all()
        or not np.isfinite(next_values).all()
    ):
        raise ValueError("GAE inputs must be finite")
    if (
        not math.isfinite(gamma)
        or not 0 <= gamma <= 1
        or not math.isfinite(gae_lambda)
        or not 0 <= gae_lambda <= 1
    ):
        raise ValueError("gamma and gae_lambda must be in [0, 1]")

    # Walk backwards so each advantage reuses the one after it:
    # A_t = delta_t + gamma * lambda * A_{t+1}, which is GAE's recursion.
    advantages = np.zeros_like(rewards)
    following_advantage = np.zeros(rewards.shape[1:], dtype=np.float64)
    for index in range(len(rewards) - 1, -1, -1):
        # Only a real termination removes the bootstrap. This environment
        # never terminates (episodes end at a time limit), and a time limit
        # says nothing about the state's value, so truncations keep it.
        bootstrap = ~terminated[index]
        # Either ending cuts the trace: the next row is the first step of a
        # different episode, so its advantage must not leak backwards.
        continue_trace = ~(terminated[index] | truncated[index])
        delta = (
            rewards[index]
            + gamma * next_values[index] * bootstrap
            - values[index]
        )
        following_advantage = (
            delta + gamma * gae_lambda * continue_trace * following_advantage
        )
        advantages[index] = following_advantage
    return advantages, advantages + values


def _flatten_env_major(values: np.ndarray) -> np.ndarray:
    """Flatten (steps, envs, ...) to environment-major rows.

    SB3 stores a rollout in this order (one environment's steps after
    another), and its minibatch permutation indexes the flattened data, so
    the order must match for the same seed to pick the same minibatches.
    """
    if values.ndim < 2:
        raise ValueError("rollout arrays must have time and environment axes")
    return np.swapaxes(values, 0, 1).reshape((-1, *values.shape[2:]))


def clipped_policy_loss(
    new_log_probabilities: torch.Tensor,
    old_log_probabilities: torch.Tensor,
    advantages: torch.Tensor,
    clip_range: float,
) -> torch.Tensor:
    """Return PPO's clipped surrogate policy loss.

    The negated mean of min(ratio * A, clip(ratio) * A), with ratio
    exp(new - old), so minimising it maximises the objective.

    Raises:
        ValueError: If the tensors differ in shape or clip_range is not
            positive and finite.
    """
    if (
        new_log_probabilities.shape != old_log_probabilities.shape
        or new_log_probabilities.shape != advantages.shape
    ):
        raise ValueError("log probabilities and advantages must match")
    if not math.isfinite(clip_range) or clip_range <= 0:
        raise ValueError("clip_range must be positive and finite")
    ratio = torch.exp(new_log_probabilities - old_log_probabilities)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    objective = torch.minimum(ratio * advantages, clipped_ratio * advantages)
    return -objective.mean()


class _ActorCritic(nn.Module):
    """Separate policy and value MLPs, laid out like SB3's MlpPolicy.

    Only the hidden width of 64 is supported (HIDDEN_SIZES). Orthogonal
    initialisation uses SB3's gains: sqrt(2) for hidden layers, 0.01 for
    the action head (a near-uniform initial policy) and 1 for the value head.
    """

    def __init__(self, observation_size: int, action_count: int) -> None:
        """Build both networks and initialise them with SB3's gains."""
        super().__init__()
        self.policy_net = nn.Sequential(
            nn.Linear(observation_size, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.value_net = nn.Sequential(
            nn.Linear(observation_size, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.action_net = nn.Linear(64, action_count)
        self.value_head = nn.Linear(64, 1)
        self._initialise_hidden(self.policy_net)
        self._initialise_hidden(self.value_net)
        self._initialise_output(self.action_net, 0.01)
        self._initialise_output(self.value_head, 1.0)

    @staticmethod
    def _initialise_hidden(network: nn.Sequential) -> None:
        """Initialise every linear layer of a hidden network."""
        for layer in network:
            if isinstance(layer, nn.Linear):
                _ActorCritic._initialise_output(layer, math.sqrt(2.0))

    @staticmethod
    def _initialise_output(layer: nn.Linear, gain: float) -> None:
        """Orthogonal weights with gain and zero bias."""
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.zeros_(layer.bias)

    def forward(
        self, observations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return action logits and state values, one per observation."""
        return (
            self.action_net(self.policy_net(observations)),
            self.value_head(self.value_net(observations)).squeeze(-1),
        )


class PPOAgent:
    """Minimal CPU PPO trainer used only for the synthetic cross-check.

    The network is the fixed HIDDEN_SIZES MLP pair; config supplies the
    learning rate, rollout and minibatch sizes, epochs, gamma and clip
    range. seed fixes weight initialisation, action sampling and minibatch
    order, each with its own generator that follows the stream SB3 uses
    when seeded the same way, so the global torch and NumPy state is
    untouched.

    Raises:
        ValueError: For invalid sizes, ent_coef or seed, or a net_arch
            other than HIDDEN_SIZES.
    """

    def __init__(
        self,
        observation_size: int,
        action_count: int,
        config: PPOConfig,
        *,
        ent_coef: float,
        seed: int,
    ) -> None:
        """Validate the setup and seed the three independent generators.

        Raises:
            ValueError: For non-positive sizes, a negative or non-finite
                ent_coef, an invalid seed, or a net_arch other than
                HIDDEN_SIZES.
        """
        if observation_size < 1 or action_count < 2:
            raise ValueError("observation and action sizes must be positive")
        if not math.isfinite(ent_coef) or ent_coef < 0:
            raise ValueError("ent_coef must be non-negative and finite")
        validate_seed(seed)
        if config.net_arch != HIDDEN_SIZES:
            raise ValueError(
                f"the scratch PPO supports only a {HIDDEN_SIZES} network"
            )
        self.observation_size = observation_size
        self.action_count = action_count
        self.config = config
        self.ent_coef = ent_coef
        self.seed = seed
        self._batch_rng = np.random.RandomState(seed)

        # Initialise the weights inside a forked RNG so the global generator is
        # left alone, then start action sampling from the state right after
        # the initialisation: that is where SB3's global generator is when it
        # starts sampling, so both draw the same numbers.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.policy = _ActorCritic(observation_size, action_count)
            action_rng_state = torch.random.get_rng_state()
        self._action_generator = torch.Generator(device="cpu")
        self._action_generator.set_state(action_rng_state)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=config.learning_rate,
            eps=ADAM_EPSILON,
        )
        self.num_timesteps = 0

    def act(
        self, observations: np.ndarray, *, deterministic: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Choose actions for a batch of observations.

        deterministic takes the most likely action and leaves the sampling
        generator untouched; otherwise actions are sampled.

        Returns:
            The actions, their log-probabilities and the state values.

        Raises:
            ValueError: For non-finite or wrongly sized observations.
        """
        tensor = self._observation_tensor(observations)
        with torch.inference_mode():
            logits, values = self.policy(tensor)
            distribution = Categorical(logits=logits)
            if deterministic:
                # The argmax draws no random numbers, so evaluating the
                # policy cannot shift the training run's sampling stream.
                actions = torch.argmax(logits, dim=-1)
            else:
                actions = torch.multinomial(
                    distribution.probs,
                    num_samples=1,
                    generator=self._action_generator,
                ).squeeze(-1)
            log_probabilities = distribution.log_prob(actions)
        return (
            actions.cpu().numpy(),
            log_probabilities.cpu().numpy(),
            values.cpu().numpy(),
        )

    def predict(
        self, observation: np.ndarray, deterministic: bool = False
    ) -> tuple[np.int64, None]:
        """Choose one action, with SB3's predict signature.

        Lets evaluation code treat this agent like an SB3 model; the second
        return value (SB3's recurrent state) is always None.
        """
        actions, _, _ = self.act(
            np.asarray(observation).reshape(1, -1),
            deterministic=deterministic,
        )
        return np.int64(actions[0]), None

    def value(self, observations: np.ndarray) -> np.ndarray:
        """Return the critic's value for each observation."""
        tensor = self._observation_tensor(observations)
        with torch.inference_mode():
            _, values = self.policy(tensor)
        return values.cpu().numpy()

    def train(
        self,
        environments: Sequence[gym.Env[np.ndarray, np.int64]],
        total_timesteps: int,
    ) -> int:
        """Train whole rollouts until total_timesteps is reached.

        Environment i is seeded with seed + i, as SB3's DummyVecEnv does,
        and reset without a seed after each episode.

        Returns:
            The steps trained, a whole number of n_steps * n_envs rollouts,
            so it can exceed total_timesteps exactly as in SB3.

        Raises:
            ValueError: Unless there are config.n_envs environments and
                total_timesteps is a positive int.
        """
        if not environments:
            raise ValueError("at least one environment is required")
        if len(environments) != self.config.n_envs:
            raise ValueError(
                f"expected {self.config.n_envs} environments, "
                f"got {len(environments)}"
            )
        if type(total_timesteps) is not int or total_timesteps < 1:
            raise ValueError("total_timesteps must be a positive integer")
        rollout_steps = self.config.n_steps * len(environments)
        # PPO only updates on a full rollout, so a budget that is not a
        # multiple of the rollout size rounds up, exactly as SB3 does.
        updates = math.ceil(total_timesteps / rollout_steps)
        observations = [
            environment.reset(seed=(self.seed + index) % 2**32)[0]
            for index, environment in enumerate(environments)
        ]

        for _ in range(updates):
            rollout, observations = self._collect_rollout(
                environments, observations
            )
            self.update(rollout)
            self.num_timesteps += rollout_steps
        return self.num_timesteps

    def update(self, rollout: Rollout) -> dict[str, float]:
        """Apply the configured PPO epochs to one fixed rollout.

        Returns:
            Means over all minibatches of policy_loss, value_loss,
            entropy and clip_fraction (the share of samples whose
            probability ratio left the clip range).

        Raises:
            ValueError: If the rollout arrays are not consistently
                (steps, envs[, observation]) shaped.
        """
        samples = self._training_samples(rollout)
        sample_count = len(samples.actions)
        totals = dict.fromkeys(
            ("policy_loss", "value_loss", "entropy", "clip_fraction"), 0.0
        )
        batch_count = 0
        for _ in range(self.config.n_epochs):
            order = torch.as_tensor(
                self._batch_rng.permutation(sample_count), dtype=torch.long
            )
            for start in range(0, sample_count, self.config.batch_size):
                indices = order[start : start + self.config.batch_size]
                for name, value in self._train_minibatch(
                    samples, indices
                ).items():
                    totals[name] += value
                batch_count += 1
        return {name: value / batch_count for name, value in totals.items()}

    def _training_samples(self, rollout: Rollout) -> _Samples:
        """Validate a rollout and flatten it into per-sample tensors.

        Advantages and returns are computed once, from the values the policy
        had while collecting, and then held fixed for every epoch. Samples
        are ordered environment by environment, as SB3 orders them.
        """
        observations = np.asarray(rollout.observations, dtype=np.float32)
        if observations.ndim != 3 or observations.shape[2] != (
            self.observation_size
        ):
            raise ValueError("rollout observations have an invalid shape")
        actions = np.asarray(rollout.actions)
        old_log_probabilities = np.asarray(
            rollout.old_log_probabilities, dtype=np.float32
        )
        values = np.asarray(rollout.values, dtype=np.float32)
        rewards = np.asarray(rollout.rewards, dtype=np.float32)
        next_values = np.asarray(rollout.next_values, dtype=np.float32)
        terminated = np.asarray(rollout.terminated, dtype=bool)
        truncated = np.asarray(rollout.truncated, dtype=bool)
        fields = (
            actions,
            old_log_probabilities,
            values,
            rewards,
            next_values,
            terminated,
            truncated,
        )
        if any(field.shape != observations.shape[:2] for field in fields):
            raise ValueError("rollout fields must have matching shapes")

        advantages, returns = compute_gae(
            rewards,
            values,
            next_values,
            terminated,
            truncated,
            self.config.gamma,
        )
        return _Samples(
            observations=torch.as_tensor(
                _flatten_env_major(observations).reshape(
                    -1, self.observation_size
                )
            ),
            actions=torch.as_tensor(
                _flatten_env_major(actions).reshape(-1), dtype=torch.long
            ),
            old_log_probabilities=torch.as_tensor(
                _flatten_env_major(old_log_probabilities).reshape(-1)
            ),
            advantages=torch.as_tensor(
                _flatten_env_major(advantages).reshape(-1),
                dtype=torch.float32,
            ),
            returns=torch.as_tensor(
                _flatten_env_major(returns).reshape(-1), dtype=torch.float32
            ),
        )

    def _train_minibatch(
        self, samples: _Samples, indices: torch.Tensor
    ) -> dict[str, float]:
        """Take one gradient step on the samples at indices.

        Returns:
            This minibatch's policy loss, value loss, entropy and clip
            fraction, measured before the step.
        """
        old_log_probabilities = samples.old_log_probabilities[indices]
        advantages = samples.advantages[indices]
        # Normalised per minibatch, not per rollout, as SB3 does. A single
        # sample has no standard deviation (it would be NaN), and the
        # epsilon guards a minibatch of identical advantages.
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (
                advantages.std() + 1e-8
            )

        logits, predicted_values = self.policy(samples.observations[indices])
        distribution = Categorical(logits=logits)
        new_log_probabilities = distribution.log_prob(samples.actions[indices])
        policy_loss = clipped_policy_loss(
            new_log_probabilities,
            old_log_probabilities,
            advantages,
            self.config.clip_range,
        )
        # SB3's defaults, so the cross-check compares like with like: an
        # unclipped value loss weighted by 0.5, and the entropy bonus
        # subtracted so that higher entropy lowers the loss.
        value_loss = torch.square(
            predicted_values - samples.returns[indices]
        ).mean()
        entropy = distribution.entropy().mean()
        loss = (
            policy_loss
            + VALUE_COEFFICIENT * value_loss
            - self.ent_coef * entropy
        )

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), MAX_GRADIENT_NORM)
        self.optimizer.step()

        # Diagnostic only: this minibatch's ratio before the step.
        ratio = torch.exp(new_log_probabilities - old_log_probabilities)
        clipped = (ratio - 1.0).abs() > self.config.clip_range
        return {
            "policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "clip_fraction": float(clipped.float().mean()),
        }

    def _collect_rollout(
        self,
        environments: Sequence[gym.Env[np.ndarray, np.int64]],
        observations: list[np.ndarray],
    ) -> tuple[Rollout, list[np.ndarray]]:
        """Step every environment n_steps times with the current policy.

        Returns the rollout and the observations to continue from. The value
        of each step's successor is taken before an episode-ending
        environment is reset, so truncations can bootstrap from it.
        """
        rollout_observations = []
        rollout_actions = []
        old_log_probabilities = []
        rollout_values = []
        rewards = []
        next_values = []
        terminated_flags = []
        truncated_flags = []

        for _ in range(self.config.n_steps):
            current_batch = np.asarray(observations, dtype=np.float32)
            actions, log_probs, values = self.act(
                current_batch, deterministic=False
            )
            next_batch = []
            step_rewards = []
            step_terminated = []
            step_truncated = []
            for index, environment in enumerate(environments):
                next_observation, reward, terminated, truncated, _ = (
                    environment.step(np.int64(actions[index]))
                )
                next_batch.append(next_observation)
                step_rewards.append(reward)
                step_terminated.append(terminated)
                step_truncated.append(truncated)

            # Evaluated here, before any environment is reset below: after a
            # reset the observation belongs to the next episode, and a
            # truncated step must bootstrap from its own successor.
            next_values.append(self.value(np.asarray(next_batch)))
            rollout_observations.append(current_batch)
            rollout_actions.append(actions)
            old_log_probabilities.append(log_probs)
            rollout_values.append(values)
            rewards.append(step_rewards)
            terminated_flags.append(step_terminated)
            truncated_flags.append(step_truncated)
            following_observations = []
            for index, environment in enumerate(environments):
                if step_terminated[index] or step_truncated[index]:
                    # Reset without a seed, so the environment continues its
                    # own random stream from the seed given in train.
                    following_observations.append(environment.reset()[0])
                else:
                    following_observations.append(next_batch[index])
            observations = following_observations

        return (
            Rollout(
                observations=np.asarray(rollout_observations),
                actions=np.asarray(rollout_actions),
                old_log_probabilities=np.asarray(old_log_probabilities),
                values=np.asarray(rollout_values),
                rewards=np.asarray(rewards),
                next_values=np.asarray(next_values),
                terminated=np.asarray(terminated_flags),
                truncated=np.asarray(truncated_flags),
            ),
            observations,
        )

    def _observation_tensor(self, observations: np.ndarray) -> torch.Tensor:
        """Validate a batch of observations and convert it to float32."""
        values = np.asarray(observations, dtype=np.float32)
        if (
            values.ndim != 2
            or values.shape[1] != self.observation_size
            or not np.isfinite(values).all()
        ):
            raise ValueError("observations must be finite and correctly sized")
        return torch.as_tensor(values)
