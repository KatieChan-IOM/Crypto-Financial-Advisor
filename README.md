# Crypto Advisor Bot

Advisor bot for active crypto portfolio management

## Status
Phase 0: project setup

## Aim
To design, build and evaluate an advisor bot for active crypto portfolio management that non-technical users can easily interact with,
and to test whether its recommendations improve on simple baselines.

## Setup

Requires Python 3.11. From the repository root, create and activate a virtual environment, then install the project and development tools:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"
```

The PyTorch dependency is pinned to its CPU-only wheel. Run checks with:

```powershell
ruff check .
pytest
```

The prototype configuration is `configs/proto.yaml`. Its dates are starting estimates; confirm the fold boundaries against the frozen evaluation protocol before fetching or loading any data. The prototype data guard rejects requests on or after the configured `test_start`.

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
