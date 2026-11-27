"""Compare the scratch PPO with SB3 on synthetic signal and noise markets.

A correctness check on SB3 only; see advisor.analysis.ppo_crosscheck. SB3
stays the sole source of reported results, and nothing here is a trial.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from advisor.analysis.ppo_crosscheck import run_crosscheck
from advisor.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run the cross-check, then print or save the JSON report.

    A relative --output is resolved against the repository root.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    config = load_config(ROOT / "configs" / "proto.yaml")
    started = time.perf_counter()
    report = run_crosscheck(
        config, progress=lambda message: print(message, file=sys.stderr)
    )
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)

    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output is None:
        print(rendered)
        return
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f"{rendered}\n", encoding="utf-8")
    print(f"Saved synthetic cross-check to {output}")


if __name__ == "__main__":
    main()
