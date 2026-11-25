"""Export a fold-1 batch as a committable evidence bundle.

Run python scripts/export_fold1.py --summary models/prototype/summary_<id>.json
after a batch of seeds. It copies the summary, the ledger and each run's
metrics, per-day validation returns, config and scaler into reports/fold1,
with a manifest of the commit, hashes and package versions. It refuses a
batch from uncommitted code (+dirty) unless --allow-dirty is given, and will
not write into a non-empty directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from advisor.training.bundle import BundleError, export_bundle

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    """Export the bundle and print the manifest path.

    A relative --summary or --output is resolved against the repository
    root. Any inconsistency in the batch is a usage error (exit status 2).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("reports") / "fold1"
    )
    parser.add_argument("--ledger", type=Path, default=ROOT / "ledger.csv")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    summary = (
        args.summary if args.summary.is_absolute() else ROOT / args.summary
    )
    output = args.output if args.output.is_absolute() else ROOT / args.output
    try:
        manifest = export_bundle(
            summary,
            ledger_path=args.ledger,
            models_root=ROOT / "models" / "prototype",
            snapshot_dir=ROOT / "data" / "snapshots",
            output_dir=output,
            lock_path=ROOT / "requirements-lock.txt",
            allow_dirty=args.allow_dirty,
        )
    except BundleError as exc:
        parser.error(str(exc))
    print(f"Evidence bundle written: {manifest}")


if __name__ == "__main__":
    main()
