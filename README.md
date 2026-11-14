# Crypto Advisor Bot

Advisor bot for active crypto portfolio management

## Status
Phases 0–2 complete: setup, data pipeline, features and the shared cost model. Next: the Gymnasium trading environment (Phase 3).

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
mypy
pytest --cov=advisor --cov-report=term-missing --cov-fail-under=85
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

Experiments should use `advisor.data.load_configured_snapshot(config, snapshot_dir)`,
which loads the file named by `snapshot_file` in the config (so the config hash
identifies the exact frozen data) and verifies it against the manifest. The
lower-level `load_snapshot` takes explicit `start` and exclusive `end` dates
and a `DataWindow`. Both check the hash, timestamp metadata and required
coverage before reading market rows, then validate the data. The dates specify
minimum coverage, not a filter: the whole snapshot is returned. Cut each
training or validation interval explicitly with `advisor.data.select_dates`
(half-open `[start, end)`) to avoid mixing the two. The older
`binance_1d_20261113.parquet` snapshot (714 bars) is a strict prefix of
revision 2 and is kept only as a frozen record; configs should pin revision 2.
Snapshot writers use a shared local
file lock; keep the lock file in place and do not modify the manifest or snapshot
files outside this writer while it runs.
The EDA notebook at `notebooks\data_eda.ipynb` flags zero-volume and flat bars;
these are retained in the data rather than silently dropped.
Open the notebook in VS Code and select the project's `.venv` Python 3.15 kernel.
The development dependencies include `ipykernel` for running it.

All prototype trials—including failed and aborted trials—count toward the deflated-Sharpe trial count. The generated `ledger.csv` is append-only and intentionally not committed. Appends take a file lock so parallel seeds cannot interleave rows, and `advisor.ledger.trial.git_revision()` records the commit with a `+dirty` suffix when the working tree has uncommitted changes, because such a run cannot be reproduced from its hash alone.

## Features
`advisor.features.compute_features` returns 12 features (6 per coin), each using bars up to and including day *t*'s close only: log returns over 1, 5, 20 and 60 days, 20-day realised volatility (sample standard deviation of daily log returns) and `log(volume_t / 20-day mean volume)`. The first 60 days are dropped as warm-up. Binance `volume` is in the base asset (BTC or ETH). Zero-volume bars would make the volume feature infinite, so they raise an error rather than being replaced silently; the frozen snapshot has none. `FoldScaler` fits a z-score on a fold's training rows only, is saved as JSON next to the model, and is applied unchanged to validation. Features are computed on the full history first and then cut with `select_dates`, so no training row loses its look-back window.

## Cost model
`advisor.costs` is the only cost function in the project. Weights are the risky-asset weights `[BTC, ETH]`, with cash implicit. Turnover is `Σ|w_new − w_old|` over those assets (cash → 100% BTC is 1.0), and cost is `turnover × fee` plus, per asset, the traded weight times a slippage rate. The slippage model is a config choice that is part of the config hash:

| `slippage_model` | Meaning | Role |
|---|---|---|
| `corwin_schultz` (window 30) | ½ × Corwin–Schultz (2012) high–low spread, mean of unclipped daily estimates over a trailing 30 days, then floored at 0 | Primary |
| `fixed_bps` (5 bps) | Constant half-spread | Optimistic bound |
| `corwin_schultz` with `slippage_window: 1` | Each day floored at 0 before averaging | Stress case |
| `none` | No slippage | Fee-only reference |

Flooring each daily estimate before averaging inflates it about threefold on this data (BTC/ETH half-spread ≈ 81/98 bps against ≈ 26/31 bps smoothed), which is why the smoothed version is primary. The choice was fixed before any validation result existed. Decisions are made at day *t*'s close and filled at day *t+1*'s open, so only data up to day *t* is used.

Limitations: the estimator is checked against an independent scalar transcription of the paper's equations and a closed-form case, not against real order-book data, which is unavailable for 2017–19. The smoothed estimate (~26 bps) is therefore an unverified proxy that probably overstates the true top-of-book spread on liquid BTC/USDT; the fixed 5 bps model brackets that from below. Results must be reported under all of these models.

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
