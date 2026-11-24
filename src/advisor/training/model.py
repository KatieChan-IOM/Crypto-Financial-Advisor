"""Stable-Baselines3 PPO construction from the hashed run configuration."""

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
    """Construct SB3 PPO with every run-affecting setting from config."""
    return PPO(
        "MlpPolicy",
        env,
        policy_kwargs={"net_arch": list(config.ppo.net_arch)},
        learning_rate=config.ppo.learning_rate,
        n_steps=config.ppo.n_steps,
        batch_size=config.ppo.batch_size,
        n_epochs=config.ppo.n_epochs,
        gamma=config.ppo.gamma,
        clip_range=config.ppo.clip_range,
        ent_coef=config.ppo.ent_coef,
        seed=config.seed if seed is None else seed,
        device=config.device,
        tensorboard_log=(
            None if tensorboard_log is None else str(tensorboard_log)
        ),
        verbose=verbose,
    )
