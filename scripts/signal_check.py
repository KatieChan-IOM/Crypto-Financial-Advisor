"""Check whether the training data carries any signal before trusting PPO.

Reads the configured snapshot and measures, on the training window only, the
autocorrelation of daily returns, the rank correlation of every feature with
the next day's return and what a fixed 60-day momentum rule earns with and
without costs. The result is exploratory (it feeds no reported number); it is
printed and written to reports/signal_check.json.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from advisor.analysis import format_signal_check, run_signal_check
from advisor.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    """Run the signal check and write its report.

    --config is the experiment YAML (default configs/proto.yaml) and --output
    the JSON report (default reports/signal_check.json).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "proto.yaml"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports" / "signal_check.json"
    )
    args = parser.parse_args(argv)

    check = run_signal_check(
        load_config(args.config), ROOT / "data" / "snapshots"
    )
    print(format_signal_check(check))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        f"{json.dumps(asdict(check), indent=2, allow_nan=False)}\n",
        encoding="utf-8",
    )
    print(f"Report written: {args.output}")


if __name__ == "__main__":
    main()
