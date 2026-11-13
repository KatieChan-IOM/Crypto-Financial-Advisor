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
pytest
```

The prototype configuration is `configs/proto.yaml`. Its dates are starting estimates; confirm the fold boundaries against the frozen evaluation protocol before fetching or loading any data. The prototype data guard rejects requests on or after the configured `test_start`.

Fetch the configured historical window once and create its local Parquet snapshot with:

```powershell
python scripts\fetch_snapshot.py
```

The fetcher excludes the configured `test_start` date and rejects incomplete daily
history. The snapshot is intentionally ignored by Git; its date range, per-symbol row
counts, and SHA-256 are recorded in the tracked `data/snapshots/snapshot_manifest.json`.
Experiments should use
`advisor.data.load_snapshot` to verify the manifest hash and enforce the prototype
date guard. The EDA notebook at `notebooks\data_eda.ipynb` flags zero-volume and
flat bars; these are retained in the data rather than silently dropped.
Open the notebook in VS Code and select the project's `.venv` Python 3.15 kernel.
The development dependencies include `ipykernel` for running it.

All prototype trials—including failed and aborted trials—count toward the deflated-Sharpe trial count. The generated `ledger.csv` is append-only and intentionally not committed.

## Structure
- `src/advisor/`: data, features, costs, environment, agents, baselines, evaluation, and ledger
- `tests/`: automated testing
- `configs/`: typed experiment configuration inputs
- `scripts/`: runnable experiment scripts
- `notebooks/`: exploration only
- `data/snapshots/`: ignored market snapshots; `snapshot_manifest.json` is tracked
- `docs/`: report and iteration log

## CI

[![CI](https://github.com/KatieChan-IOM/Crypto-Financial-Advisor/actions/workflows/ci.yml/badge.svg)](https://github.com/KatieChan-IOM/Crypto-Financial-Advisor/actions/workflows/ci.yml)
