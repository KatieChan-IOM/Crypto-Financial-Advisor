"""Ask a saved fold-1 policy for one day's advice, from the command line.

Prints the recommendation, the policy's probabilities, the reasons behind
it, the holding it starts from and the track record so far, then the risk
warning. Only fold-1 validation days are allowed; the sealed test period is
refused. --json prints the same advice as JSON, for the planned chat
interface's get_recommendation function.

Example:
    python scripts/advise.py --model models/prototype/<run-id>/final_policy.zip
        --date 2019-08-01
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

from advisor.advice import Advice, format_advice, recommend
from advisor.config import load_config
from advisor.training.fold import prepare_fold_data

ROOT = Path(__file__).resolve().parents[1]


def advice_json(advice: Advice) -> str:
    """Return advice as indented JSON, with dates as ISO strings."""

    def default(value: object) -> str:
        """Encode the timestamps json cannot encode by itself."""
        if isinstance(value, pd.Timestamp):
            return value.date().isoformat()
        raise TypeError(f"cannot encode {type(value).__name__}")

    return json.dumps(asdict(advice), indent=2, default=default)


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments, compute the advice and print it.

    Relative --config and --model paths are resolved against the
    repository root. Exits with a usage message if the model file is
    missing or the date is not a validation decision day.
    """
    parser = argparse.ArgumentParser(
        description="Get one day's advice from a saved fold-1 PPO policy."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/proto.yaml"),
        help="experiment YAML the policy was trained with "
        "(default: configs/proto.yaml)",
    )
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="saved PPO model zip from a fold-1 run",
    )
    parser.add_argument(
        "--date",
        required=True,
        help="decision day, YYYY-MM-DD, within fold-1 validation",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the advice as JSON"
    )
    args = parser.parse_args(argv)
    config_path = (
        args.config if args.config.is_absolute() else ROOT / args.config
    )
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    if not model_path.is_file():
        parser.error(f"model file does not exist: {model_path}")

    config = load_config(config_path)
    data = prepare_fold_data(config, ROOT / "data" / "snapshots")
    model = PPO.load(model_path, device="cpu")
    try:
        advice = recommend(model, config, data, args.date)
    except ValueError as error:
        parser.error(str(error))
    print(advice_json(advice) if args.json else format_advice(advice))


if __name__ == "__main__":
    main()
