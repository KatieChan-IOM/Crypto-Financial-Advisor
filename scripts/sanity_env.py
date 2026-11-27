"""Plot training-window equity curves for random and constant policies.

A check of the trading environment before any learning (see
advisor.analysis.env_sanity): constant-BTC must equal buy-and-hold from the
first fill, otherwise the script stops without writing the plot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from advisor.analysis.env_sanity import (
    check_buy_and_hold,
    plot_equity_curves,
    run_sanity,
)
from advisor.config import load_config
from advisor.data import load_configured_snapshot

ROOT = Path(__file__).parents[1]


def main() -> None:
    """Run the sanity check and save the equity curves.

    Raises SystemExit if constant-BTC differs from buy-and-hold.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports") / "trading_env_sanity.png",
    )
    args = parser.parse_args()

    config = load_config(ROOT / "configs" / "proto.yaml")
    market = load_configured_snapshot(config, ROOT / "data" / "snapshots")
    run = run_sanity(config, market)
    # Check before writing anything: a plot of an environment that fails its
    # own sanity test could be mistaken for a valid one.
    try:
        equity = check_buy_and_hold(
            run.curves["100% BTC"][-1],
            run.market,
            run.decision_days,
            run.btc_entry_cost,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Constant-BTC equals buy-and-hold: {equity:.6f}")

    plot_equity_curves(run.curves, args.output)
    print(f"Saved equity curves to {args.output}")


if __name__ == "__main__":
    main()
