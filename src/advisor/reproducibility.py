"""Reproducibility helpers for CPU experiments."""

import random

import numpy as np
import torch

from advisor._validation import validate_seed


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and CPU PyTorch with deterministic algorithms.

    ``seed`` must be a plain ``int`` from 0 to ``2**32 - 1``: other types raise
    ``TypeError`` and out-of-range values raise ``ValueError``.

    Side effect: turns on ``torch.use_deterministic_algorithms`` for the whole
    process, so any later non-deterministic torch operation raises. Gymnasium
    environments and Stable-Baselines3 take their own seeds and are seeded by
    the caller from the same value.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    validate_seed(seed)

    random.seed(seed)
    np.random.seed(seed)
    # Only the CPU generator: the config requires device 'cpu'.
    torch.random.default_generator.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
