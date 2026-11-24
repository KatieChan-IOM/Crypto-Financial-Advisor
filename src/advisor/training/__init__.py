"""Stable-Baselines3 training pipeline for the fold-1 prototype.

``prepare_fold_data`` slices and scales the frozen snapshot, ``build_ppo``
constructs the SB3 model from the hashed config, and ``run_seed`` and
``run_seeds`` train, evaluate and record whole runs. SB3 produces every
reported result.
"""

from advisor.training.fold import TrainingData, prepare_fold_data
from advisor.training.model import build_ppo
from advisor.training.run import run_seed, run_seeds
from advisor.training.summary import RunResult, summarize_runs

__all__ = [
    "RunResult",
    "TrainingData",
    "build_ppo",
    "prepare_fold_data",
    "run_seed",
    "run_seeds",
    "summarize_runs",
]
