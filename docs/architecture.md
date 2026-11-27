# Architecture

A map of the code for anyone changing it. For *why* the methods are what they
are, see [methods.md](methods.md); for the history of decisions, see
[log.md](log.md).

## Data flow

```mermaid
flowchart LR
    A[Binance via ccxt] -->|fetch_binance_ohlcv| B[validate_ohlcv]
    B -->|write_snapshot| C[(Parquet snapshot + manifest)]
    C -->|load_configured_snapshot: hash + guard| D[market frame]
    D -->|compute_features| E[12 features]
    E -->|select_dates| F[train / validation slices]
    F -->|FoldScaler fit on train only| G[scaled features]
    G --> H[CryptoAllocEnv]
    D --> H
    H -->|build_ppo + PPOTrainingCallback| I[SB3 PPO policy]
    I -->|evaluate_policy| J[PerformanceMetrics]
    D -->|baselines| J
    J --> K[(metrics.json, ledger.csv)]
```

## Package layout (`src/advisor/`)

| Module | Responsibility |
|---|---|
| `config.py` | Typed, validated experiment config (`ExperimentConfig`, `WindowConfig`, `PPOConfig`, `EnvSettings`) and its stable hashes. The single source of truth for anything that changes a run. |
| `_validation.py`, `reproducibility.py` | One seed-range check; `seed_everything` for deterministic CPU runs. |
| `data/` | `fetch` (ccxt, retries, pagination), `validation` (`validate_ohlcv`), `window` (the `DataWindow` guard: the prototype phase stops at the configured test start, the development phase at the sealed path's start, 17 August 2020, and only `full_evaluation` reads past it), `snapshot` (frozen Parquet + manifest, hash-verified loading, `select_dates`). |
| `features/` | `engineering` (the 12 features, 60-day warm-up) and `scaler` (`FoldScaler`, fitted on training rows only). |
| `costs/` | The only cost model: Corwin–Schultz spread, slippage rates, `compute_costs`. |
| `execution.py` | `ACTION_WEIGHTS` (what each action means) and `execute_trade_step`: drift → fill → cost → intraday return. Shared by the environment and the baselines. |
| `env/` | `CryptoAllocEnv`, the Gymnasium environment. |
| `baselines/` | Buy-and-hold BTC and ETH, monthly equal-weight, cash and the random-policy draws, all run through the shared execution engine. |
| `eval/` | `calculate_metrics`, the policy `rollout_policy` / `evaluate_policy`, `stats` (Sharpe standard error and bootstrap interval, PSR, DSR, Holm adjustment and the Ledoit-Wolf test) and `signal` (autocorrelation and rank IC). |
| `training/` | `fold` (data slices), `model` (`build_ppo`), `callback`, `run` (`run_seed`, `run_seeds`, CLI), `references` (the baselines and the five slippage scenarios), `daily` (per-day validation CSV and the statistics computed from it), `null` (the random-policy null), `bundle` (exports a batch as a committable evidence bundle, refusing untraceable ones), `curves` (reads a batch's TensorBoard learning curves into a CSV with provenance, and the median and quartile band across seeds) and `summary`. |
| `ledger/` | Append-only, file-locked trial ledger with external backups. |
| `crosscheck/` | A from-scratch PPO used only to cross-check SB3. Never a source of reported results. |
| `analysis/` | Diagnostics that feed no reported result: `signal_check` (training-window-only autocorrelation, rank IC and a fixed momentum rule), `slippage_calibration` (the half-spread measured from Binance trade files), `env_sanity` (constant-policy equity curves and the buy-and-hold check), `synthetic_check` (SB3 on planted-signal and pure-noise markets), `ppo_crosscheck` (the scratch PPO against SB3), `shap_smoke` (exact grouped Shapley values end to end, timed, with KernelSHAP as an optional cross-check) and `fold1_diagnostics` (an exposure-matched static-mix reference per run and the sealed test's minimum detectable Sharpe difference). |
| `advice/` | The advisor: `recommend` follows a saved policy through validation to one decision day and returns its action, the contrast (next most likely action), occlusion-based reasons over seven per-coin concepts (a low-confidence flag when no concept supports the action) and the track record so far against buy-and-hold BTC; `format_advice` renders it in plain English with the risk warning. Refuses the sealed test period. Reports what a policy does; never trains, selects or scores one. `shapley` computes exact grouped Shapley values from all coalitions in one batch; `ensemble` (`SeedEnsemble`) averages the seeds' action probabilities, the single "PPO" policy H1 tests. |
| `synthetic.py` | Planted-signal and pure-noise markets for diagnostics, and the seeding of training and held-out segments they share. |

`scripts/` holds thin command-line entry points (`advise`, `train_ppo`, `fetch_snapshot`,
`sanity_env`, `shap_smoke`, `synthetic_learning_check`, `ppo_crosscheck`,
`signal_check`, `calibrate_slippage`, `export_fold1`, `export_learning_curves`,
`fold1_diagnostics`).
Each one parses arguments, calls one function in `src/` and prints or saves
the result. Library code lives in `src/` so it is type-checked, measured by
coverage and importable by tests.

## Dependency direction

A module may import only from its own layer or an earlier one:

1. `config`, `_validation`, `reproducibility`
2. `data`, `costs`
3. `features`, `execution`
4. `env`, `baselines`, `eval`
5. `ledger`, `synthetic`, `crosscheck`
6. `training`, `analysis`, `advice`
7. `scripts`

`advisor.eval.rollout` imports the environment only for type annotations, so
`import advisor.ledger` stays free of gymnasium, pandas and torch (a test guards
this). `tests/test_architecture.py` enforces the layer order on every module,
including lazy imports, and fails when a new top-level module is not assigned a
layer.

## Invariants to preserve

These are enforced by code or tests; a change that weakens one needs a decision
recorded in `log.md`.

1. **No look-ahead.** Features and slippage for a decision at close *t* use
   data up to day *t* only; the fill is at the open of *t+1*.
2. **Fold-only scaling.** Scaler statistics come from the training slice only.
3. **Test block stays closed.** Prototype loaders go through `DataWindow` and
   raise for any date on or after the test start.
4. **One cost function and one execution engine.** The environment and the
   baselines must agree by construction.
5. **Long-or-cash.** Weights are non-negative and sum to at most 1.
6. **A config hash identifies a run.** Anything that changes training or the
   environment is a config field. Do not add run-affecting constants elsewhere.
7. **Every trial is recorded.** Failed and aborted runs get ledger rows too.
8. **Stable-Baselines3 produces all reported results.**

## Where to change things

| To… | Change… |
|---|---|
| Add a feature | `features/engineering.py`; update `OBSERVATION_SIZE`'s consumers, and the concept groups in `advice/advisor.concept_groups` (the SHAP smoke test reuses them) |
| Add a slippage model | `config.SlippageModel`, `costs/models.slippage_rates`, and the table in `methods.md` |
| Add a reward | `config.RewardType`, `CryptoAllocEnv._reward`, `EnvSettings` validation |
| Add a performance metric | `eval.metrics.PerformanceMetrics` **and** `ledger.trial.TrialRecord` (a test checks they agree); this changes the ledger header, so migrate `ledger.csv` first |
| Add a PPO hyperparameter | `config.PPOConfig`, `configs/proto.yaml`, `training/model.build_ppo` (it changes `config_hash`) |
| Support another fold | `training/fold.prepare_fold_data` and the fold and split written by `training/run` (they describe fold 1 only today) |

## Testing

- CI runs on `ubuntu-latest`; development is on Windows, so tests must be
  platform-independent and offline.
- `tests/helpers.py` builds small synthetic markets. Prefer them to the frozen
  snapshot, except for tests that check the committed snapshot itself.
- Behaviour is pinned by hand-worked examples (costs, drift, metrics, GAE) and
  by guard tests (look-ahead, fold-only scaling, next-open fills, test-block
  guard, reproducibility). Keep a guard test beside any new invariant.
- Run what CI runs before every commit:

```powershell
.\.venv\Scripts\ruff.exe format src tests scripts
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\mypy.exe
.\.venv\Scripts\pytest.exe -q --cov=advisor --cov-fail-under=85
```
