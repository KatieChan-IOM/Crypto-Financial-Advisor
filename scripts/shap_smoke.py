"""Run a grouped Shapley smoke test on PPO validation action probabilities.

Computes exact grouped Shapley values for five validation days of a saved
model and times them; see advisor.analysis.shap_smoke. The values are not
interpreted. If the optional shap package is installed
(pip install -e .[explain]), KernelSHAP is run as a cross-check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO

from advisor.analysis.shap_smoke import run_shap_smoke
from advisor.config import load_config
from advisor.training.fold import prepare_fold_data

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Explain five validation days of a saved model; print a JSON report.

    Relative --config and --model paths are resolved against the
    repository root. Exits with a message if the model file is missing.
    """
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
    config_path = (
        args.config if args.config.is_absolute() else ROOT / args.config
    )
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    if not model_path.is_file():
        parser.error(f"model file does not exist: {model_path}")

    config = load_config(config_path)
    data = prepare_fold_data(config, ROOT / "data" / "snapshots")
    model = PPO.load(model_path, device="cpu")
    report = run_shap_smoke(
        model, config, data.validation_features, data.validation_market
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
