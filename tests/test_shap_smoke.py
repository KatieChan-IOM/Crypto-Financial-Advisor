from __future__ import annotations

import numpy as np
import pytest

from advisor.features.engineering import feature_columns
from scripts.shap_smoke import expand_group_mask, feature_groups


def test_feature_groups_cover_all_observation_columns() -> None:
    groups = feature_groups(feature_columns())

    assert list(groups) == [
        "recent trend",
        "volatility",
        "trading activity",
        "current holding",
    ]
    assert [len(indices) for indices in groups.values()] == [8, 2, 2, 3]
    grouped_indices = sorted(
        index for indices in groups.values() for index in indices
    )
    assert grouped_indices == list(range(15))


def test_expand_group_mask_selects_whole_feature_groups() -> None:
    groups = feature_groups(feature_columns())
    baseline = np.zeros(15)
    baseline[12] = 1
    observation = np.arange(15, dtype=float) + 10
    masks = np.array([[0, 0, 0, 0], [1, 0, 0, 1]])

    expanded = expand_group_mask(masks, baseline, observation, groups)

    np.testing.assert_array_equal(expanded[0], baseline)
    trend = list(groups["recent trend"])
    holdings = list(groups["current holding"])
    np.testing.assert_array_equal(
        expanded[1, trend + holdings], observation[trend + holdings]
    )
    volatility = list(groups["volatility"])
    activity = list(groups["trading activity"])
    np.testing.assert_array_equal(
        expanded[1, volatility + activity],
        baseline[volatility + activity],
    )


def test_expand_group_mask_rejects_nonbinary_masks() -> None:
    groups = feature_groups(feature_columns())

    with pytest.raises(ValueError, match="binary"):
        expand_group_mask(
            np.array([[0, 0.5, 0, 0]]),
            np.zeros(15),
            np.ones(15),
            groups,
        )
