"""Tests for advisor.advice.shapley, the exact grouped Shapley values.

The values are checked against cases whose Shapley values are known in
closed form (additive and pure-interaction games), against the efficiency
property, and for their input validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from advisor.advice.shapley import (
    MAX_EXACT_GROUPS,
    coalition_masks,
    group_shapley_values,
)

# Three groups covering a five-entry vector.
GROUPS = {"a": (0, 1), "b": (2,), "c": (3, 4)}


def test_masks_enumerate_every_coalition_once() -> None:
    """2**k distinct 0/1 rows, all off first and all on last."""
    masks = coalition_masks(3)

    assert masks.shape == (8, 3)
    assert len({tuple(row) for row in masks}) == 8
    np.testing.assert_array_equal(masks[0], [0, 0, 0])
    np.testing.assert_array_equal(masks[-1], [1, 1, 1])


@pytest.mark.parametrize("count", [0, MAX_EXACT_GROUPS + 1, 2.0])
def test_masks_reject_an_unusable_group_count(count) -> None:
    """Zero groups, too many for exact enumeration, or a non-int fail."""
    with pytest.raises(ValueError, match="group_count"):
        coalition_masks(count)  # type: ignore[arg-type]


def test_an_additive_policy_gets_each_groups_own_effect() -> None:
    """For an additive output, a group's value is exactly its own effect.

    The output is 2*x0 + x1 - 3*x2 + 0*x3, so with everything moving from
    0 to 1 the values are a: 3, b: -3, c: 0.
    """

    def outputs(rows: np.ndarray) -> np.ndarray:
        """One additive output."""
        return (rows @ np.array([2.0, 1.0, -3.0, 0.0, 0.0]))[:, None]

    values, base = group_shapley_values(
        outputs, np.ones(5), np.zeros(5), GROUPS
    )

    np.testing.assert_allclose(values[:, 0], [3.0, -3.0, 0.0])
    np.testing.assert_allclose(base, [0.0])


def test_a_pure_interaction_is_split_equally() -> None:
    """An output that needs both a and b on splits its effect between them.

    The output is 1 only when a and b are both on; each gets 1/2 and c,
    which it ignores, gets nothing (symmetry and the null-player property).
    """

    def outputs(rows: np.ndarray) -> np.ndarray:
        """One output, on only with entries 0 and 2 both set."""
        return (rows[:, 0] * rows[:, 2])[:, None]

    values, _ = group_shapley_values(outputs, np.ones(5), np.zeros(5), GROUPS)

    np.testing.assert_allclose(values[:, 0], [0.5, 0.5, 0.0])


def test_values_add_up_to_the_change_for_every_output() -> None:
    """Efficiency: each output's values sum to f(observation) - f(baseline)."""
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(5, 4))

    def outputs(rows: np.ndarray) -> np.ndarray:
        """Four softmax outputs of a random linear map, like a policy."""
        logits = rows @ weights
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    observation = rng.normal(size=5)
    baseline = rng.normal(size=5)

    values, base = group_shapley_values(outputs, observation, baseline, GROUPS)

    full = outputs(observation[None, :])[0]
    np.testing.assert_allclose(values.sum(axis=0), full - base, atol=1e-12)
    # Probabilities sum to one, so the values of every group sum to zero
    # across actions.
    np.testing.assert_allclose(values.sum(axis=1), 0.0, atol=1e-12)


def test_a_policy_returning_the_wrong_rows_is_rejected() -> None:
    """One output row per coalition is required, and it must be finite."""
    with pytest.raises(ValueError, match="one finite row per mask"):
        group_shapley_values(
            lambda rows: np.ones((1, 4)), np.ones(5), np.zeros(5), GROUPS
        )
    with pytest.raises(ValueError, match="one finite row per mask"):
        group_shapley_values(
            lambda rows: np.full((len(rows), 4), np.nan),
            np.ones(5),
            np.zeros(5),
            GROUPS,
        )
