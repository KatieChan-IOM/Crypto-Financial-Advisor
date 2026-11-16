# Crypto Advisor Bot

Advisor bot for active crypto portfolio management

## Status
Phase 4 PPO prototype are implemented: setup, data
pipeline, features, environment, evaluation, baselines, trial ledger and the
three-seed fold-1 training pipeline.
The
Phase 4 SHAP and from-scratch PPO checks also done.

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

Feature-tail decision: training-only standardisation showed one
`btc_volume_change` value at 7.224 standard deviations and one
`eth_volume_change` value at 5.725; the other ten features had no training
values beyond 5 standard deviations. The prototype does not clip z-scores:
choosing a cap from two observations would be arbitrary and could suppress
rare information. Revisit only through a pre-specified training-only
sensitivity, without choosing a cap from validation or test results.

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

## Trading environment
`advisor.env.CryptoAllocEnv` exposes the 12 training-scaled features and the
current cash/BTC/ETH weights, and accepts four long-or-cash allocations: cash,
100% BTC, 100% ETH and 50/50. Decisions use the close at day *t*, fill at the
open of day *t+1*, charge the shared fee/slippage model at the fill and account
for overnight and intraday weight drift. Build it with
`CryptoAllocEnv.from_config(config, features, market)` so that every setting
comes from the hashed config, including `episode_length`.

Every episode has exactly `episode_length` steps from a random start inside the
window. The environment has no terminal state, so episodes end by truncation
only. The default reward is the differential Sharpe ratio, calculated from
exponentially weighted moments of net returns with averaging rate `dsr_eta`. The
first returns use plain sample averages, and the reward stays zero for the first
20 steps (`DSR_BURN_IN`) because it divides by variance^1.5 and is unusable on
a handful of returns. The `volatility_penalized_return` ablation is net return
minus `vol_penalty` times the estimated volatility; `vol_penalty` is a
placeholder until the reward variants are compared in task 10.

Limitation: crypto trades around the clock, so the next open is almost the same
price as the previous close (median gap about 0.4 bp for BTC and 1 bp for ETH
in the training window). A fill at the next open therefore models no real
execution delay; it guards against look-ahead, and the cost model carries the
realism. The differential-Sharpe reward also uses running mean and second
moment statistics that are not included in the observation, so it is not a
fully observed Markov reward process. A fill-at-open-t+2 sensitivity is not
implemented yet.

Sanity equity curves for the random and constant policies can be generated from
the frozen training window with:

```powershell
python scripts\sanity_env.py
```

The script stops with an error if constant-BTC differs from buying at the first
fill and holding. By default, the plot is written to
`reports\trading_env_sanity.png`.

## Evaluation and baselines
`advisor.env.execute_trade_step` is the shared close-to-next-open execution
engine used by the environment and baselines. `advisor.baselines.buy_and_hold_btc`
enters BTC at the first next open and holds; `monthly_equal_weight` enters
50/50 at the first next open, then rebalances at the first UTC calendar-day
open of each month. Both accept the same fee and slippage settings as the
environment and return daily after-cost portfolio results.

`advisor.eval.calculate_metrics` reports geometrically annualised return
(365-day year), annualised Sharpe (sample standard deviation), Sortino (zero
minimum acceptable return and downside RMS over all days), peak-to-trough
maximum drawdown, cumulative risky-asset turnover, cumulative costs, and the
fraction of days with risky exposure. Undefined Sharpe or Sortino ratios are
`None`; drawdown is reported as a non-positive fraction.

The append-only `ledger.csv` records the fold, validation/test split, fee,
slippage model, training timesteps, checkpoint and Sharpe in addition to the
existing run metadata and metrics. Each `TrialRecord` has a UUID `run_id` as
soon as it is created, so model and report paths can be keyed to it before the
ledger row is written.

Run the fold-1 PPO prototype from the repository root with:

```powershell
python scripts\train_ppo.py --config configs\proto.yaml
```

By default this runs three seeds beginning with the configured seed; pass
`--seeds 7 11 13` to choose three to five explicit seeds. Each run evaluates
the deterministic policy and both baselines on the same 92 validation returns,
then appends its result or failure to `ledger.csv`. Config, scaler, checkpoints
and per-run metrics are saved under `models\prototype`; TensorBoard logs are in
`runs\prototype`. Open them with `tensorboard --logdir runs\prototype` to
inspect episode reward, entropy, KL, value loss and action frequencies.
The command prints the per-seed metrics and PPO median/IQR.

Everything that shapes a training run is in the config, so `config_hash`
identifies it: the PPO hyperparameters, `ppo.n_envs` (parallel environments),
`ppo.net_arch` (hidden layer sizes) and `checkpoint_milestones` (the steps at
which a checkpoint is saved; none may exceed `total_timesteps`). A 100,000-step
run therefore needs its own config. `config.experiment_hash` is the same hash
without the seed, for grouping the seeds of one experiment.

Fold-1 validation is descriptive only: with 92 days its Sharpe standard error
is about 2, so do not rank seeds, claim a baseline win or select checkpoints
from validation. The prototype guard rejects test-block dates.

Run the optional grouped KernelSHAP smoke test after installing its extra:

```powershell
uv sync --extra dev --extra explain
python scripts\shap_smoke.py --config configs\proto.yaml --model models\prototype\<run-id>\final_policy.zip
```

It explains action probabilities for the first five fold-1 validation
decisions, grouped as recent trend, volatility, trading activity, and current
holding. It reports runtime only; the SHAP values are not interpreted or used
to select a policy.

The optional from-scratch PPO correctness cross-check is synthetic-only:

```powershell
python scripts\ppo_crosscheck.py --output reports\ppo_crosscheck.json
```

It compares paired seeds 7, 8 and 9 on planted-signal and pure-noise markets
using the fixed PPO configuration (10,000 requested steps per run).
Stable-Baselines3 remains the source of every reported result; this exercise
is only a correctness cross-check.

Run the repeatable synthetic diagnostic with:

```powershell
python scripts\synthetic_learning_check.py --timesteps 10000 --seeds 11 12 13
```

It trains SB3 PPO on separate planted-signal and pure-noise synthetic markets,
fits each scaler on its synthetic training segment only, and reports
in-sample and fresh synthetic-segment metrics. It does not read the frozen
project snapshot and does not create ledger trials; its outputs are diagnostics,
not project-data results.
Run the one-seed synthetic reward-variant smoke test with:

```powershell
python scripts\synthetic_learning_check.py --reward volatility_penalized_return --timesteps 1024 --seeds 7 --oos-segments 1
```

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
