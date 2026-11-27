"""Check SB3 PPO on planted-signal and pure-noise synthetic markets.

A diagnostic only; see advisor.analysis.synthetic_check. It reads no
project data, writes no ledger row and counts as no trial.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from advisor._validation import validate_seed
from advisor.analysis.synthetic_check import run_synthetic_check
from advisor.config import REWARD_TYPES, load_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run the synthetic check, then print or save the JSON report.

    --timesteps is the requested budget; the trained steps are rounded up
    to whole rollouts and reported per run. A relative --output is taken
    from the current directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    parser.add_argument("--oos-segments", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reward", choices=REWARD_TYPES)
    args = parser.parse_args()
    if args.timesteps < 1 or args.oos_segments < 1:
        parser.error("--timesteps and --oos-segments must be positive")
    try:
        for seed in args.seeds:
            validate_seed(seed)
    except ValueError as exc:
        parser.error(str(exc))

    # Same single-thread setting as real runs, so results do not depend on
    # the machine's core count.
    torch.set_num_threads(1)
    config = load_config(ROOT / "configs" / "proto.yaml")
    if args.reward is not None:
        config = replace(config, reward=args.reward)
    report = run_synthetic_check(
        config, args.seeds, args.timesteps, args.oos_segments
    )

    rendered = json.dumps(report, indent=2)
    if args.output is None:
        print(rendered)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(f"{rendered}\n", encoding="utf-8")
    print(f"Saved synthetic diagnostic to {args.output}")


if __name__ == "__main__":
    main()
