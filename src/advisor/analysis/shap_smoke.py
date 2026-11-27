"""Grouped Shapley smoke test on PPO validation action probabilities.

Checks that grouped Shapley values can be computed for a trained model and
times them against the advisor's five-second latency budget. The values
are not interpreted and are never used to select a model.

The values are exact: with seven concept groups (advisor.advice
.concept_groups) every one of the 2**7 = 128 coalitions is evaluated in one
batched policy call (advisor.advice.shapley). An earlier version ran
shap.KernelExplainer over the same coalitions; its time per day was almost
all library overhead, not policy calls. When the optional shap package is
installed, KernelSHAP is still run once per day as a cross-check and the
largest difference is reported.

Why groups rather than the 15 raw inputs: exact values need every subset
of the players, 2**15 = 32,768 policy calls for 15 inputs, and the groups
read better ("ETH's trading volume") than raw feature names.
"""

from __future__ import annotations

import importlib.util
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
from advisor.advice.shapley import expand_group_mask, group_shapley_values
from advisor.config import ExperimentConfig
from advisor.env import ACTION_COUNT, CryptoAllocEnv
from advisor.eval.rollout import rollout_policy
from advisor.features.engineering import feature_columns

EXPLANATION_DAYS = 5
Groups = dict[str, tuple[int, ...]]

__all__ = [
    "EXPLANATION_DAYS",
    "expand_group_mask",
    "explain_observation",
    "kernel_shap_values",
    "run_shap_smoke",
    "validation_observations",
]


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
        The report: method, groups, the shape of each day's values, timing
        of the exact computation and, if shap is installed, the largest
        difference from KernelSHAP.
    """
    observations = validation_observations(model, config, features, market)
    groups = concept_groups(feature_columns())
    baseline = concept_baseline()
    # One untimed call so one-off start-up costs (torch kernels) are not
    # charged to the first explained day.
    explain_observation(model, observations[0], baseline, groups)
    start = time.perf_counter()
    values = [
        explain_observation(model, observation, baseline, groups)
        for observation in observations
    ]
    elapsed = time.perf_counter() - start
    report: dict[str, Any] = {
        "status": "ok",
        "method": "exact grouped Shapley values (all coalitions)",
        "output": "action probabilities",
        "validation_days": len(observations),
        "feature_groups": list(groups),
        "coalitions_per_day": 2 ** len(groups),
        "shap_value_shapes": [list(value.shape) for value in values],
        "elapsed_seconds": round(elapsed, 6),
        "seconds_per_day": round(elapsed / len(observations), 6),
        "notice": (
            "Smoke test only; Shapley values are not interpreted as "
            "model-selection evidence."
        ),
    }
    if importlib.util.find_spec("shap") is not None:
        differences = [
            float(
                np.max(
                    np.abs(
                        kernel_shap_values(
                            model, observation, baseline, groups
                        )
                        - value
                    )
                )
            )
            for observation, value in zip(observations, values, strict=True)
        ]
        report["kernel_shap_max_abs_difference"] = max(differences)
    return report


def explain_observation(
    model: PPO,
    observation: np.ndarray,
    baseline: np.ndarray,
    groups: Groups,
) -> np.ndarray:
    """Return exact grouped Shapley values for one observation.

    Returns:
        A (groups, actions) array; each action's column sums to its
        probability on observation minus its probability with every group
        at baseline.

    Raises:
        ValueError: If the values have another shape or are not finite.
    """
    values, _ = group_shapley_values(
        lambda rows: policy_probabilities(model, rows),
        observation,
        baseline,
        groups,
    )
    expected_shape = (len(groups), ACTION_COUNT)
    if values.shape != expected_shape or not np.isfinite(values).all():
        raise ValueError(f"unexpected Shapley values: shape={values.shape}")
    return values


def kernel_shap_values(
    model: PPO,
    observation: np.ndarray,
    baseline: np.ndarray,
    groups: Groups,
) -> np.ndarray:
    """Return KernelSHAP's grouped values, as a cross-check of the exact ones.

    All 2**groups coalitions are enumerated (nsamples) with no feature
    selection, so the result should match explain_observation up to
    rounding. Needs the optional shap package.

    Returns:
        A (groups, actions) array.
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
    # l1_reg=0 turns off feature selection so every group gets a value.
    values = explainer.shap_values(
        np.ones((1, group_count), dtype=float),
        nsamples=2**group_count,
        l1_reg=0.0,
    )
    return _stack_per_action(values)[0]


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
