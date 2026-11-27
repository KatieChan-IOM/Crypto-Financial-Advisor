"""KernelSHAP smoke test on PPO validation action probabilities.

Only checks that SHAP runs on a trained model and returns well-formed values
(four concept groups by four actions). The values are not interpreted and
are never used to select a model. SHAP is an optional dependency
(pip install -e .[explain]).

Why groups rather than the 15 raw inputs: exact Shapley values need every
subset of the players, which is 2**15 = 32,768 policy calls per explained
day for 15 inputs but only 2**4 = 16 for four groups. The groups (from
advisor.advice.concept_groups) also read better ("recent trend") than raw
feature names.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from advisor.advice import (
    concept_baseline,
    concept_groups,
    policy_probabilities,
)
from advisor.config import ExperimentConfig
from advisor.env import ACTION_COUNT, CryptoAllocEnv
from advisor.eval.rollout import rollout_policy
from advisor.features.engineering import feature_columns

EXPLANATION_DAYS = 5
Groups = dict[str, tuple[int, ...]]


def run_shap_smoke(
    model: PPO,
    config: ExperimentConfig,
    features: pd.DataFrame,
    market: pd.DataFrame,
) -> dict[str, Any]:
    """Explain EXPLANATION_DAYS validation days and build the JSON report.

    Args:
        model: A trained SB3 PPO policy.
        config: Experiment config.
        features: Scaled validation features.
        market: Validation market.

    Returns:
        The report: method, groups, the shape of each day's SHAP values
        and timing. Needs the optional shap package.
    """
    observations = validation_observations(model, config, features, market)
    groups = concept_groups(feature_columns())
    baseline = concept_baseline()
    start = time.perf_counter()
    shapes = [
        explain_observation(model, observation, baseline, groups)
        for observation in observations
    ]
    elapsed = time.perf_counter() - start
    return {
        "status": "ok",
        "method": "KernelSHAP",
        "output": "action probabilities",
        "validation_days": len(observations),
        "feature_groups": list(groups),
        "shap_value_shapes": [list(shape) for shape in shapes],
        "elapsed_seconds": round(elapsed, 3),
        "seconds_per_day": round(elapsed / len(observations), 3),
        "notice": (
            "Smoke test only; SHAP values are not interpreted as "
            "model-selection evidence."
        ),
    }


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


def explain_observation(
    model: PPO,
    observation: np.ndarray,
    baseline: np.ndarray,
    groups: Groups,
) -> tuple[int, ...]:
    """Run exact grouped KernelSHAP for one observation.

    All 2**groups coalitions are enumerated, so the attribution is exact
    rather than sampled. Needs the optional shap package.

    Returns:
        The shape of the SHAP values, (1, groups, actions).

    Raises:
        ValueError: If the values have another shape or are not finite.
    """
    # Imported here so the module works without the optional extra.
    import shap

    group_count = len(groups)

    def predict_masks(masks: np.ndarray) -> np.ndarray:
        """Return action probabilities with the masked groups switched on."""
        expanded = expand_group_mask(masks, baseline, observation, groups)
        return policy_probabilities(model, expanded)

    # SHAP works in coalition space: one binary player per group, "all off"
    # as the background and "all on" as the point to explain.
    explainer = shap.KernelExplainer(
        predict_masks,
        np.zeros((1, group_count), dtype=float),
        feature_names=list(groups),
    )
    # nsamples = 2**groups enumerates every coalition (exact values);
    # l1_reg=0 turns off feature selection so every group gets a value.
    values = explainer.shap_values(
        np.ones((1, group_count), dtype=float),
        nsamples=2**group_count,
        l1_reg=0.0,
    )
    values = _stack_per_action(values)
    expected_shape = (1, group_count, ACTION_COUNT)
    if values.shape != expected_shape or not np.isfinite(values).all():
        raise ValueError(f"unexpected KernelSHAP values: shape={values.shape}")
    return values.shape


def validation_observations(
    model: PPO,
    config: ExperimentConfig,
    features: pd.DataFrame,
    market: pd.DataFrame,
) -> list[np.ndarray]:
    """Collect EXPLANATION_DAYS consecutive validation observations.

    The deterministic policy is rolled out from the first validation row,
    so the observations include its own holdings.

    Raises:
        ValueError: If the slice is shorter than EXPLANATION_DAYS.
    """
    env = CryptoAllocEnv.from_config(
        config,
        features,
        market,
        episode_length=EXPLANATION_DAYS,
        random_start=False,
    )
    try:
        rollout = rollout_policy(model, env, seed=config.seed)
    finally:
        env.close()
    if len(rollout.observations) != EXPLANATION_DAYS:
        raise ValueError("validation slice is shorter than the smoke test")
    return [observation.copy() for observation in rollout.observations]


def _stack_per_action(values: Any) -> np.ndarray:
    """Return SHAP values as (rows, groups, actions), whatever shap returned.

    Older shap versions return one array per action; newer ones return a
    single array, without the action axis when there is one output.
    """
    if isinstance(values, list):
        return np.stack(values, axis=-1)
    values = np.asarray(values)
    return values[..., np.newaxis] if values.ndim == 2 else values
