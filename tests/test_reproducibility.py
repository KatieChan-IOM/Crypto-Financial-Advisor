"""Seed validation and deterministic seeding."""

import random

import numpy as np
import pytest
import torch

from advisor._validation import MAX_SEED, validate_seed
from advisor.reproducibility import seed_everything


@pytest.fixture
def restore_deterministic_mode():
    """``seed_everything`` changes a process-wide torch setting."""
    previous = torch.are_deterministic_algorithms_enabled()
    yield
    torch.use_deterministic_algorithms(previous)


def test_seed_repeats_python_numpy_and_cpu_torch_sequences() -> None:
    seed_everything(23)
    first = (random.random(), np.random.random(), torch.rand(3))

    seed_everything(23)
    second = (random.random(), np.random.random(), torch.rand(3))

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])


def test_different_seeds_give_different_sequences() -> None:
    seed_everything(23)
    first = (random.random(), np.random.random(), torch.rand(3))
    seed_everything(24)
    second = (random.random(), np.random.random(), torch.rand(3))

    assert first[0] != second[0]
    assert first[1] != second[1]
    assert not torch.equal(first[2], second[2])


def test_seeding_turns_on_deterministic_torch_algorithms(
    restore_deterministic_mode: None,
) -> None:
    torch.use_deterministic_algorithms(False)

    seed_everything(5)

    assert torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("seed", [0, 1, MAX_SEED])
def test_seeds_inside_the_range_are_accepted(seed: int) -> None:
    validate_seed(seed)


@pytest.mark.parametrize(
    "seed", [-1, MAX_SEED + 1, 1.0, "7", None, True, np.int64(7)]
)
def test_validate_seed_rejects_anything_but_an_int_in_range(
    seed: object,
) -> None:
    with pytest.raises(ValueError, match="seed must be between 0 and"):
        validate_seed(seed)


@pytest.mark.parametrize("seed", [1.0, "7", None, True, np.int64(7)])
def test_seed_everything_rejects_non_integers(seed: object) -> None:
    with pytest.raises(TypeError, match="seed must be an integer"):
        seed_everything(seed)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [-1, MAX_SEED + 1])
def test_seed_everything_rejects_seeds_out_of_range(seed: int) -> None:
    with pytest.raises(ValueError, match="seed must be between 0 and"):
        seed_everything(seed)
