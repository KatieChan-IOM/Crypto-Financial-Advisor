"""Describe what the fold-1 evidence can show: exposure and power.

Reads the committed bundle in reports/fold1 (each run's
validation_daily.csv and config.yaml) and the frozen snapshot, and prints a
JSON report; see advisor.analysis.fold1_diagnostics. Nothing in it ranks or
selects a policy.

    python scripts/fold1_diagnostics.py > reports/fold1_diagnostics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from advisor.analysis.fold1_diagnostics import run_fold1_diagnostics

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    """Print the exposure-matched comparison and the power estimate.

    A relative --bundle is resolved against the repository root.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, default=Path("reports") / "fold1"
    )
    args = parser.parse_args(argv)
    bundle = args.bundle if args.bundle.is_absolute() else ROOT / args.bundle
    try:
        report = run_fold1_diagnostics(bundle, ROOT / "data" / "snapshots")
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
