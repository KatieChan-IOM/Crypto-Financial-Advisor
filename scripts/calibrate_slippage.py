"""Measure the real half-spread from Binance trade files for the cost model.

Downloads the aggregated-trade files of evenly spaced training-window days
(never validation or test), checks each against Binance's published SHA-256,
estimates the half-spread paid by market orders and compares it with the
Corwin-Schultz values the cost model used on the same days. Needs network
access; the files are cached under data/calibration (git-ignored) and the
report, with each file's URL and hash, is saved to
reports/slippage_calibration.json.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from advisor.analysis.slippage_calibration import (
    DEFAULT_SAMPLE_DAYS,
    FetchBytes,
    fetch_bytes,
    format_calibration,
    run_slippage_calibration,
)
from advisor.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def main(
    argv: list[str] | None = None, *, fetch: FetchBytes = fetch_bytes
) -> None:
    """Run the calibration, print it and write the JSON report.

    --days is the number of evenly spaced training days (default 12),
    --cache-dir where downloads are kept and --output the report path.
    fetch replaces the network download (for tests).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "proto.yaml"
    )
    parser.add_argument("--days", type=int, default=DEFAULT_SAMPLE_DAYS)
    parser.add_argument(
        "--cache-dir", type=Path, default=ROOT / "data" / "calibration"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "slippage_calibration.json",
    )
    args = parser.parse_args(argv)

    result = run_slippage_calibration(
        load_config(args.config),
        ROOT / "data" / "snapshots",
        args.cache_dir,
        n_days=args.days,
        fetch=fetch,
    )
    print(format_calibration(result))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        f"{json.dumps(asdict(result), indent=2, allow_nan=False)}\n",
        encoding="utf-8",
    )
    print(f"Report written: {args.output}")


if __name__ == "__main__":
    main()
