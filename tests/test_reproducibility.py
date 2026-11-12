import random

import numpy as np
import torch

from advisor.reproducibility import seed_everything


def test_seed_repeats_python_numpy_and_cpu_torch_sequences() -> None:
    seed_everything(23)
    first = (random.random(), np.random.random(), torch.rand(3))

    seed_everything(23)
    second = (random.random(), np.random.random(), torch.rand(3))

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])
