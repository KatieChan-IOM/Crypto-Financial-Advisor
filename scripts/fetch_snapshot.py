"""Fetch and freeze Binance candles for the configured prototype window.

Fetches daily BTC/ETH candles from ``data_start`` up to, but excluding,
``test_start`` of the config, so the test block is never requested, and
writes them as a new write-once snapshot under ``data/snapshots``. Point the
config's ``snapshot_file`` at the new file afterwards (this script does not),
so the run's config hash names the data it reads. This is the only script
that uses the live API.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from advisor.config import load_config
from advisor.data.fetch import fetch_binance_ohlcv
from advisor.data.snapshot import write_snapshot
from advisor.data.window import DataWindow

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Fetch the configured window from Binance and freeze it as a snapshot.

    ``--snapshot-date`` labels the file with the day the data was fetched
    (default: today, local time). To freeze again on the same day, pass
    ``--revision`` of at least 2 rather than overwriting the first file.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "proto.yaml"
    )
    parser.add_argument(
        "--snapshot-date", type=date.fromisoformat, default=date.today()
    )
    parser.add_argument(
        "--revision",
        type=int,
        help="distinguish another snapshot on the same date",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    window = DataWindow(config.phase, config.window.test_start)
    data = fetch_binance_ohlcv(
        config.window.data_start, config.window.test_start, window
    )
    snapshot = write_snapshot(
        data,
        ROOT / "data" / "snapshots",
        args.snapshot_date,
        revision=args.revision,
    )
    print(f"Snapshot written: {snapshot}")


if __name__ == "__main__":
    main()
