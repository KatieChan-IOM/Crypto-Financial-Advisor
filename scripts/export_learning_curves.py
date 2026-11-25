"""Export a batch's learning curves as a CSV beside its evidence bundle.

Run python scripts/export_learning_curves.py --summary
reports/fold1/summary.json --output reports/fold1/learning_curves.csv after
exporting a bundle. It reads each run's TensorBoard event file (git-ignored,
under runs/prototype) into one tidy CSV, writes a provenance file beside it
and refuses to overwrite either. A curve that does not end where its run did,
or whose final validation Sharpe differs from the recorded one, is an error.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from advisor.training.curves import CurveError, export_learning_curves

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    """Export the curves and print where the provenance file went.

    A relative --summary, --output or --runs-root is resolved against the
    repository root. Any mismatch between the logs and the summary is a usage
    error (exit status 2).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--runs-root", type=Path, default=Path("runs") / "prototype"
    )
    args = parser.parse_args(argv)

    def under_root(path: Path) -> Path:
        """Resolve a relative path against the repository root."""
        return path if path.is_absolute() else ROOT / path

    try:
        provenance = export_learning_curves(
            under_root(args.summary),
            under_root(args.runs_root),
            under_root(args.output),
        )
    except CurveError as exc:
        parser.error(str(exc))
    print(f"Learning curves written; provenance: {provenance}")


if __name__ == "__main__":
    main()
