# Crypto Advisor Bot

Advisor bot for active crypto portfolio management

## Status
Phase 1: data pipeline (in progress)

## Aim
To design, build and evaluate an advisor bot for active crypto portfolio management that non-technical users can easily interact with,
and to test whether its recommendations improve on simple baselines.

## Setup

Requires Python 3.15. From the repository root, create and activate a virtual environment, then install the project and development tools:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYYAML_FORCE_LIBYAML = "0"
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"
Remove-Item Env:PYYAML_FORCE_LIBYAML
```

The PyTorch dependency is pinned to its CPU-only wheel. The environment variable
selects PyYAML's pure-Python implementation on Windows, where PyYAML does not yet
publish a Python 3.15 wheel. Run checks with:

```powershell
ruff check .
ruff format --check src tests scripts
pytest
```

This Python codebase follows a 79-character line limit; Ruff checks naming, whitespace,
and formatting in CI.

The prototype configuration is `configs/proto.yaml`. The first two-year window starts
on 17 August 2017, with the 60-day feature warm-up inside that window. Training uses
16 October 2017 to 16 May 2019; validation uses 17 May to 16 August 2019. The
prototype data guard rejects dates on or after the first test start, 17 August 2019.
Consequently, the usable fitting period is shorter than two years.

Fetch the configured historical window once and create its local Parquet snapshot with:

```powershell
python scripts\fetch_snapshot.py
```

For an additional snapshot on the same day, pass `--revision 2` (or a higher
unused revision); existing snapshots are never overwritten.

The fetcher excludes the configured `test_start` date and rejects incomplete daily
history. The two existing frozen Parquet snapshots are tracked in Git together with
their date ranges, per-symbol row counts and SHA-256 hashes in
`data/snapshots/snapshot_manifest.json`. Other snapshots remain ignored until
explicitly selected for version control.

Experiments should use `advisor.data.load_snapshot`, passing the required `start`
and exclusive `end` dates as well as a `DataWindow`. The loader checks the hash,
timestamp metadata and required coverage before reading market rows, then validates
the data. The dates specify minimum coverage, not a filter: the loader returns the
whole snapshot. Explicitly select each training or validation interval before
fitting or evaluating to avoid mixing the two. Snapshot writers use a shared local
file lock; keep the lock file in place and do not modify the manifest or snapshot
files outside this writer while it runs.
The EDA notebook at `notebooks\data_eda.ipynb` flags zero-volume and flat bars;
these are retained in the data rather than silently dropped.
Open the notebook in VS Code and select the project's `.venv` Python 3.15 kernel.
The development dependencies include `ipykernel` for running it.

All prototype trials—including failed and aborted trials—count toward the deflated-Sharpe trial count. The generated `ledger.csv` is append-only and intentionally not committed.

## Structure
- `src/advisor/`: data, features, costs, environment, agents, baselines, evaluation, and ledger
- `tests/`: automated testing
- `configs/`: typed experiment configuration inputs
- `scripts/`: runnable experiment scripts
- `notebooks/`: exploration only
- `data/snapshots/`: selected frozen snapshots and their tracked manifest
- `docs/`: report and iteration log

## CI

[![CI](https://github.com/KatieChan-IOM/Crypto-Financial-Advisor/actions/workflows/ci.yml/badge.svg)](https://github.com/KatieChan-IOM/Crypto-Financial-Advisor/actions/workflows/ci.yml)
