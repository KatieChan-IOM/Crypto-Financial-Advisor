"""Stable-Baselines3 PPO construction from the hashed run configuration.

No VecNormalize wrapper is used on purpose: the features are already
scaled with the fold's training statistics, and normalising them a second time
would hide scaling bugs.
"""

from __future__ import annotations

from pathlib import Path

from gymnasium import Env
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from advisor.config import ExperimentConfig


def build_ppo(
    config: ExperimentConfig,
    env: Env | VecEnv,
    *,
    seed: int | None = None,
    tensorboard_log: str | Path | None = None,
    verbose: int = 0,
) -> PPO:
    """Construct SB3 PPO with every run-affecting setting from config.

    seed overrides config.seed so diagnostics can train several seeds
    from one config. Hyperparameters, network architecture and device are
    config fields and so part of config_hash.
    tensorboard_log is the directory SB3 writes event files to; None
    disables logging.
    """
    return PPO(
        "MlpPolicy",
        env,
        # The config stores a tuple (hashable, immutable); SB3 wants a list.
        policy_kwargs={"net_arch": list(config.ppo.net_arch)},
        learning_rate=config.ppo.learning_rate,
        n_steps=config.ppo.n_steps,
        batch_size=config.ppo.batch_size,
        n_epochs=config.ppo.n_epochs,
        gamma=config.ppo.gamma,
        clip_range=config.ppo.clip_range,
        ent_coef=config.ppo.ent_coef,
        seed=config.seed if seed is None else seed,
        # Always the config's device, which validation pins to "cpu": GPU
        # kernels are not bit-reproducible, and every run must be.
        device=config.device,
        tensorboard_log=(
            None if tensorboard_log is None else str(tensorboard_log)
        ),
        verbose=verbose,
    )
