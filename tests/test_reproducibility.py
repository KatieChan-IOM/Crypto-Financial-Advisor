"""Seed validation and deterministic seeding.

Covers validate_seed (the single range check used wherever a seed enters
the system) and seed_everything (which seeds Python, NumPy and CPU torch
and switches torch to deterministic algorithms for the whole process). The
restore_deterministic_mode fixture undoes that process-wide switch for
every test here that calls seed_everything, so none of them leaks it into
later tests.
"""

import random

import numpy as np
import pytest
import torch

from advisor._validation import MAX_SEED, validate_seed
from advisor.reproducibility import seed_everything


@pytest.fixture
def restore_deterministic_mode():
    """Restore torch's deterministic-algorithms flag after the test.

    seed_everything changes it for the whole process, which would
    otherwise leak into every later test.
    """
    previous = torch.are_deterministic_algorithms_enabled()
    yield
    torch.use_deterministic_algorithms(previous)


def test_seed_repeats_python_numpy_and_cpu_torch_sequences(
    restore_deterministic_mode: None,
) -> None:
    """Seeding twice with one seed repeats all three random streams.

    Python's, NumPy's and CPU torch's generators each feed training, so a
    stream left unseeded would make same-seed runs differ.
    """
    seed_everything(23)
    first = (random.random(), np.random.random(), torch.rand(3))

    seed_everything(23)
    second = (random.random(), np.random.random(), torch.rand(3))

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])


def test_different_seeds_give_different_sequences(
    restore_deterministic_mode: None,
) -> None:
    """Different seeds give different draws from all three streams.

    Without this, the repeat test would also pass if seed_everything
    ignored its argument.
    """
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
    """Seeding switches torch to deterministic algorithms.

    Non-deterministic kernels could make same-seed runs diverge. The flag is
    forced off first so that the assertion shows seed_everything set it.
    """
    torch.use_deterministic_algorithms(False)

    seed_everything(5)

    assert torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("seed", [0, 1, MAX_SEED])
def test_seeds_inside_the_range_are_accepted(seed: int) -> None:
    """Both ends of 0..MAX_SEED are valid seeds.

    The parameters are the lowest seed, the next one and MAX_SEED
    (2**32 - 1), the largest value NumPy's legacy seeding takes.
    """
    validate_seed(seed)


@pytest.mark.parametrize(
    "seed", [-1, MAX_SEED + 1, 1.0, "7", None, True, np.int64(7)]
)
def test_validate_seed_rejects_anything_but_an_int_in_range(
    seed: object,
) -> None:
    """validate_seed accepts only a plain int from 0 to MAX_SEED.

    The parameters include values just outside the range and look-alikes
    (a float, a string, None, a bool and a NumPy integer), so a recorded
    seed is always a plain int.
    """
    with pytest.raises(ValueError, match="seed must be between 0 and"):
        validate_seed(seed)


@pytest.mark.parametrize("seed", [1.0, "7", None, True, np.int64(7)])
def test_seed_everything_rejects_non_integers(seed: object) -> None:
    """seed_everything raises TypeError for non-integers.

    The parameters are look-alikes (a float, a string, None, a bool and a
    NumPy integer) refused before the range check, so a wrong type is not
    reported as a range error.
    """
    with pytest.raises(TypeError, match="seed must be an integer"):
        seed_everything(seed)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [-1, MAX_SEED + 1])
def test_seed_everything_rejects_seeds_out_of_range(seed: int) -> None:
    """Integers just outside 0..MAX_SEED raise ValueError.

    The parameters sit one step below and above the range, where an
    off-by-one in the bounds would show.
    """
    with pytest.raises(ValueError, match="seed must be between 0 and"):
        seed_everything(seed)
