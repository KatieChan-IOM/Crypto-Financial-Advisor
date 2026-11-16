"""Run a small KernelSHAP smoke test on PPO validation action probabilities."""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from advisor.config import ExperimentConfig, load_config
from advisor.env import (
    ACTION_COUNT,
    HOLDING_COUNT,
    OBSERVATION_SIZE,
    CryptoAllocEnv,
)
from advisor.features.engineering import feature_columns

ROOT = Path(__file__).resolve().parents[1]
EXPLANATION_DAYS = 5


def feature_groups(columns: list[str]) -> dict[str, tuple[int, ...]]:
    """Map the 12 market features and three weights into four groups."""
    groups = {
        "recent trend": tuple(
            index for index, name in enumerate(columns) if "_ret_" in name
        ),
        "volatility": tuple(
            index
            for index, name in enumerate(columns)
            if name.endswith("_vol_20d")
        ),
        "trading activity": tuple(
            index
            for index, name in enumerate(columns)
            if name.endswith("_volume_change")
        ),
        "current holding": tuple(
            range(len(columns), len(columns) + HOLDING_COUNT)
        ),
    }
    indices = [index for group in groups.values() for index in group]
    if len(columns) != len(feature_columns()) or sorted(indices) != list(
        range(OBSERVATION_SIZE)
    ):
        raise ValueError(
            "expected 12 market features plus three holding weights"
        )
    return groups


def expand_group_mask(
    masks: np.ndarray,
    baseline: np.ndarray,
    observation: np.ndarray,
    groups: dict[str, tuple[int, ...]],
) -> np.ndarray:
    """Expand binary group masks to full PPO observations."""
    masks = np.asarray(masks, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    observation = np.asarray(observation, dtype=float)
    if masks.ndim == 1:
        masks = masks.reshape(1, -1)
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

    expanded = np.broadcast_to(baseline, (len(masks), len(baseline))).copy()
    for group_index, indices in enumerate(groups.values()):
        selected = masks[:, group_index].astype(bool)
        expanded[np.ix_(selected, indices)] = observation[list(indices)]
    return expanded


def action_probabilities(model: PPO, observations: np.ndarray) -> np.ndarray:
    """Return PPO's categorical action probabilities for each observation."""
    tensor = torch.as_tensor(
        observations, dtype=torch.float32, device=model.device
    )
    with torch.inference_mode():
        probabilities = (
            model.policy.get_distribution(tensor)
            .distribution.probs.detach()
            .cpu()
            .numpy()
        )
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != ACTION_COUNT
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("PPO returned invalid action probabilities")
    return probabilities


def explain_observation(
    model: PPO,
    observation: np.ndarray,
    baseline: np.ndarray,
    groups: dict[str, tuple[int, ...]],
) -> tuple[int, ...]:
    """Run exact four-group KernelSHAP for one validation observation."""
    import shap

    group_count = len(groups)

    def predict_masks(masks: np.ndarray) -> np.ndarray:
        expanded = expand_group_mask(masks, baseline, observation, groups)
        return action_probabilities(model, expanded)

    explainer = shap.KernelExplainer(
        predict_masks,
        np.zeros((1, group_count), dtype=float),
        feature_names=list(groups),
    )
    values = explainer.shap_values(
        np.ones((1, group_count), dtype=float),
        nsamples=2**group_count,
        l1_reg=0.0,
    )
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    else:
        values = np.asarray(values)
        if values.ndim == 2:
            values = values[..., np.newaxis]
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
    """Collect five consecutive fold-1 validation observations."""
    env = CryptoAllocEnv.from_config(
        config,
        features,
        market,
        episode_length=EXPLANATION_DAYS,
        random_start=False,
    )
    observations: list[np.ndarray] = []
    try:
        observation, _ = env.reset(seed=config.seed)
        for _ in range(EXPLANATION_DAYS):
            observations.append(observation.copy())
            action, _ = model.predict(observation, deterministic=True)
            observation, _, _, truncated, _ = env.step(
                int(np.asarray(action).item())
            )
            if truncated:
                break
    finally:
        env.close()
    if len(observations) != EXPLANATION_DAYS:
        raise ValueError("validation slice is shorter than the smoke test")
    return observations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/proto.yaml"),
        help="experiment YAML (default: configs/proto.yaml)",
    )
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="saved PPO model zip from a fold-1 run",
    )
    args = parser.parse_args()
    config_path = args.config
    model_path = args.model
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.is_file():
        parser.error(f"model file does not exist: {model_path}")

    if importlib.util.find_spec("shap") is None:
        raise SystemExit(
            "SHAP is optional; install it with "
            "`uv sync --extra dev --extra explain`."
        )

    from train_ppo import prepare_fold_data

    config = load_config(config_path)
    data = prepare_fold_data(config, ROOT / "data" / "snapshots")
    model = PPO.load(model_path, device="cpu")
    observations = validation_observations(
        model, config, data.validation_features, data.validation_market
    )
    groups = feature_groups(feature_columns())
    baseline = np.zeros(OBSERVATION_SIZE, dtype=float)
    baseline[len(feature_columns())] = 1.0  # all cash

    start = time.perf_counter()
    shapes = [
        explain_observation(model, observation, baseline, groups)
        for observation in observations
    ]
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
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
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
