"""Exact grouped Shapley values of the policy's action probabilities.

With k concept groups there are 2**k coalitions (16 for four groups, 128
for the seven per-coin concepts), so the Shapley values can be computed
exactly from one batched policy call instead of being estimated by
KernelSHAP. A group that is "off" takes the baseline's values (training
average, all cash); "on" takes the observation's. For group i,

    phi_i = sum over coalitions S without i of
            |S|! (k - |S| - 1)! / k! * [v(S + i) - v(S)],

where v(S) is the action probabilities with the groups in S on. The values
of each action sum to v(all on) - v(all off) (efficiency), which
tests/test_shapley.py checks along with agreement with KernelSHAP.
"""

from __future__ import annotations

from collections.abc import Callable
from math import factorial

import numpy as np

Groups = dict[str, tuple[int, ...]]
# 2**12 coalitions is still one small batch; beyond that exact enumeration
# stops being the cheap option and a sampling estimator would be needed.
MAX_EXACT_GROUPS = 12


def coalition_masks(group_count: int) -> np.ndarray:
    """Return every coalition of group_count groups as 0/1 rows.

    Row r has group i on when bit i of r is set, so row 0 is all off and
    the last row all on.

    Raises:
        ValueError: Unless group_count is an int from 1 to MAX_EXACT_GROUPS.
    """
    if (
        type(group_count) is not int
        or not 1 <= group_count <= MAX_EXACT_GROUPS
    ):
        raise ValueError(
            f"group_count must be an integer from 1 to {MAX_EXACT_GROUPS}"
        )
    rows = np.arange(2**group_count)[:, None]
    return ((rows >> np.arange(group_count)) & 1).astype(float)


def expand_group_mask(
    masks: np.ndarray,
    baseline: np.ndarray,
    observation: np.ndarray,
    groups: Groups,
) -> np.ndarray:
    """Turn binary group masks into full policy observations.

    Args:
        masks: One row per coalition, one 0/1 column per group.
        baseline: Values for a group switched off.
        observation: Values for a group switched on.
        groups: Observation indices of each group.

    Returns:
        One full observation per mask row.

    Raises:
        ValueError: For non-binary masks or mismatched vectors.
    """
    masks = np.atleast_2d(np.asarray(masks, dtype=float))
    baseline = np.asarray(baseline, dtype=float)
    observation = np.asarray(observation, dtype=float)
    if (
        masks.ndim != 2
        or masks.shape[1] != len(groups)
        or not np.isin(masks, (0.0, 1.0)).all()
    ):
        raise ValueError("masks must contain one binary column per group")
    if (
        baseline.ndim != 1
        or observation.shape != baseline.shape
        or not np.isfinite(baseline).all()
        or not np.isfinite(observation).all()
    ):
        raise ValueError("baseline and observation must be matching vectors")

    # broadcast_to returns a read-only view, hence the copy. np.ix_ selects
    # the coalitions with the group on and that group's columns together,
    # so each group is overwritten as a block.
    expanded = np.broadcast_to(baseline, (len(masks), len(baseline))).copy()
    for group_index, indices in enumerate(groups.values()):
        selected = masks[:, group_index].astype(bool)
        expanded[np.ix_(selected, indices)] = observation[list(indices)]
    return expanded


def group_shapley_values(
    probabilities: Callable[[np.ndarray], np.ndarray],
    observation: np.ndarray,
    baseline: np.ndarray,
    groups: Groups,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact grouped Shapley values and the all-off prediction.

    Args:
        probabilities: Maps (rows, observation size) observations to
            (rows, actions) action probabilities.
        observation: The observation to explain.
        baseline: Values a switched-off group takes.
        groups: Observation indices of each group, in output order.

    Returns:
        (values, base): values has shape (groups, actions), and each
        action's column sums to the observation's probability minus base,
        the probabilities with every group off.

    Raises:
        ValueError: For invalid vectors, too many groups, or a policy that
            does not return one finite row per coalition.
    """
    group_count = len(groups)
    masks = coalition_masks(group_count)
    outputs = np.asarray(
        probabilities(expand_group_mask(masks, baseline, observation, groups)),
        dtype=float,
    )
    if (
        outputs.ndim != 2
        or outputs.shape[0] != len(masks)
        or not np.isfinite(outputs).all()
    ):
        raise ValueError("the policy must return one finite row per mask")
    sizes = masks.sum(axis=1).astype(int)
    # Weight of a coalition of size s that excludes the group being scored.
    weights = np.array(
        [
            factorial(size) * factorial(group_count - size - 1)
            for size in range(group_count)
        ],
        dtype=float,
    ) / factorial(group_count)
    values = np.zeros((group_count, outputs.shape[1]))
    for group in range(group_count):
        bit = 1 << group
        without = np.flatnonzero((np.arange(len(masks)) & bit) == 0)
        gains = outputs[without + bit] - outputs[without]
        values[group] = weights[sizes[without]] @ gains
    return values, outputs[0].copy()
