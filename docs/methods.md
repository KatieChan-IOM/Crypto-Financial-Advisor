# Methods and design decisions

This page holds the rationale that used to live in the README: what each stage
of the pipeline does, the conventions it follows and the limitations that must
be reported with any result. Chronological decisions and review findings are in
[log.md](log.md); the module map and data flow are in
[architecture.md](architecture.md).

## Data

The prototype configuration is `configs/proto.yaml`. The two-year window starts
on 17 August 2017, with the 60-day feature warm-up inside it. Training uses
16 October 2017 to 16 May 2019 and validation uses 17 May to 16 August 2019
(both half-open, so the end dates are exclusive). The data guard rejects any
date on or after the first test start, 17 August 2019, so the usable fitting
period is shorter than two years.

Fetch the configured window once and freeze it as a local Parquet snapshot:

```powershell
python scripts\fetch_snapshot.py
```

To add a second snapshot on the same day, pass `--revision 2` (or a higher,
unused revision). Existing snapshots are never overwritten.

- The fetcher excludes the configured `test_start` date and rejects
  incomplete daily history.
- The two existing frozen snapshots are tracked in Git together with their
  date ranges, per-symbol row counts and SHA-256 hashes in
  `data/snapshots/snapshot_manifest.json`. Other snapshots stay ignored until
  they are explicitly selected for version control.
- `binance_1d_20261113.parquet` (714 bars) is a strict prefix of revision 2
  and is kept only as a frozen record. Configs should pin revision 2.
- Snapshot writers share a local file lock. Keep the lock file in place and do
  not edit the manifest or the snapshot files outside the writer while it runs.

Experiments load data with
`advisor.data.load_configured_snapshot(config, snapshot_dir)`. It reads the
file named by `snapshot_file` in the config, so the config hash identifies the
exact frozen data, and it verifies the file against the manifest. The
lower-level `load_snapshot` takes explicit `start` and exclusive `end` dates
and a `DataWindow`.

Both functions check the hash, the timestamp metadata and the required
coverage before reading any market rows, then validate the data. The dates
state the *minimum coverage*, not a filter: the whole snapshot is returned.
Cut each training or validation interval explicitly with
`advisor.data.select_dates` (half-open `[start, end)`) so the two never mix.

`notebooks/data_eda.ipynb` flags zero-volume and flat bars. They are kept in
the data rather than dropped silently. Open it in VS Code with the project's
`.venv` Python 3.15 kernel (`ipykernel` is in the development extras). It loads
the snapshot the config pins, through the verifying loader.

### Is there any signal to learn?

`python scripts\signal_check.py` answers that on the training window only
(nothing from validation or test feeds a statistic; a test rewrites every later
day and checks the report does not move) and writes `reports\signal_check.json`:

- the autocorrelation of each coin's daily log returns at lags 1 to 5, against
  the 95% white-noise band;
- the rank information coefficient (Spearman) of each of the 12 features with
  the next day's log return, with a block-bootstrap interval and Holm-adjusted
  p-values across the 12;
- a fixed 60-day momentum rule (long each coin whose trailing 60-day return is
  positive, cash otherwise) next to the buy-and-hold references, with and
  without costs. The rule has no fitted parameter, so its training-window
  result is not an overfit, but it is exploratory evidence about the data and
  never a project result.

Reading it on the frozen snapshot (577 next-day returns): daily returns are
essentially uncorrelated with their own past (only one of ten lags leaves the
band, by 0.001), no feature has a rank IC beyond 0.09 in size and none survives
the Holm correction, and BTC and ETH returns correlate at 0.70. The momentum
rule nevertheless earns +119% (Sharpe 1.07) after the primary costs (3 bp
slippage) against +36% (0.65) for buy-and-hold BTC, by sitting out the 2018
decline (+82% under the original Corwin–Schultz costs): what the data offers is
slow trend filtering, not daily prediction.

## Features

`advisor.features.compute_features` returns 12 features, six per coin. Each
uses bars up to and including day *t*'s close only:

| Feature | Definition |
|---|---|
| `ret_1d`, `ret_5d`, `ret_20d`, `ret_60d` | Log close-to-close return over that many days |
| `vol_20d` | Sample standard deviation of the last 20 daily log returns |
| `volume_change` | `log(volume_t / mean of the last 20 volumes)` |

The first 60 days are dropped as warm-up. Binance `volume` is in the base
asset (BTC or ETH). A zero-volume bar would make `volume_change` infinite, so
it raises an error instead of being replaced silently; the frozen snapshot has
none.

`FoldScaler` fits a z-score on a fold's training rows only, is saved as JSON
next to the model and is applied unchanged to validation. Features are
computed on the full history first and cut with `select_dates` afterwards, so
no training row loses its look-back window.

**Feature-tail decision.** After training-only standardisation, one
`btc_volume_change` value was at 7.224 standard deviations and one
`eth_volume_change` value at 5.725; the other ten features had no training
value beyond 5. The prototype does not clip z-scores: choosing a cap from two
observations would be arbitrary and could suppress rare information. Revisit
this only through a pre-specified, training-only sensitivity analysis, never by
choosing a cap from validation or test results.

## Cost model

`advisor.costs` is the only cost function in the project. Weights are the
risky-asset weights `[BTC, ETH]` with cash implicit. Turnover is
`sum(|w_new - w_old|)` over those assets, so cash to 100% BTC is 1.0. Cost is
`turnover * fee` plus, per asset, the traded weight times a slippage rate. The
slippage model is a config choice and part of the config hash:

| `slippage_model` | Meaning | Role |
|---|---|---|
| `fixed_bps` (3 bps) | Constant half-spread of 3 bp of price | **Primary**, set from the measurement below |
| `fixed_bps` at twice the value (6 bps) | | Slippage stress (the Evaluation Plan's "slippage doubled") |
| `corwin_schultz` (window 30) | Half the Corwin–Schultz (2012) high–low spread: the mean of unclipped daily estimates over a trailing 30 days, then floored at 0 | Stress case (the original primary) |
| `corwin_schultz` with `slippage_window: 1` | Each day floored at 0 before averaging | Harshest stress case |
| `none` | No slippage | Fee-only reference |

Every run scores the policy (replayed, not retrained) and every reference
under all five, so each table shows how much a result depends on the slippage
assumption. Decisions are made at day *t*'s close and filled at day *t+1*'s
open (or later with `fill_delay`), so only data up to day *t* is used.

### Measured slippage

The level of the daily-bar model could not be checked against order-book data,
which is unavailable for 2017–19, so `python scripts\calibrate_slippage.py`
measures it from Binance's public aggregated-trade files instead. A taker buy
executes at the ask and a taker sell at the bid, so within a second the
volume-weighted price paid by buyers minus the price received by sellers is the
quoted spread, and half of it over the mid price is the slippage a market order
pays. The script samples 12 evenly spaced training days for each coin (never a
validation or test day), checks every zip against the SHA-256 Binance
publishes beside it, and records each file's URL and hash in
`reports\slippage_calibration.json`. Results:

- The measured half-spread averages **1.9 bp for BTC and 2.6 bp for ETH** over
  the 12 days. It was widest in late 2017 (3 to 9 bp across the four sampled
  days) and about 1.1 bp (BTC) and 1.7 bp (ETH) on average from March 2018.
  Ten-second buckets give similar values except on the thinnest day (16
  October 2017, where they are up to twice as large).
- The 30-day Corwin–Schultz estimate on the same days averages about 35 bp for
  both coins, 18 times and 13 times the measurement, and is **uncorrelated with
  it** (Spearman correlation 0.00 over the 24 coin-days; 0.17 for the daily
  version). It is noise at the wrong level, not a noisy version of the truth.
- A unit of turnover therefore costs about 12 bp (10 fee plus 2 slippage), not
  the 45 bp the model charged. At the same turnover the policy's training cost
  of about 25 bp a day would have been about 8 bp.

This is why 3 bp (slightly above the measured averages, and covering the late
2017 days) is the primary. The change was made after three validation trials
existed, so it is recorded as a deviation from the Project Design Document's
Corwin–Schultz choice; the evidence is independent of any validation result and
the old model stays in every table. **Limitations of the measurement:** it
covers days when both a buy and a sell occurred within a second, which are the
active ones, and the spread of small orders only. Order size is small for the
intended retail user; a large order would pay more. The twelve days are a
sample, not a census.

## Trading environment

`advisor.env.CryptoAllocEnv` exposes the 12 training-scaled features and the
current cash/BTC/ETH weights (15 values, `float32`). It accepts four
long-or-cash allocations: cash, 100% BTC, 100% ETH and 50/50. A decision uses
the close of day *t* and fills at the open of day *t+1*. The shared fee and
slippage model is charged at the fill, and weights drift overnight (before the
fill) and intraday (after it).

Build the environment with `CryptoAllocEnv.from_config(config, features,
market)` so every setting comes from the hashed config, including
`episode_length`. `EnvSettings` is the only other way to configure it.

Every episode starts in cash at a random start inside the window and ends by
truncation, because there is no terminal state; this lets learners keep
bootstrapping from the final value. How starts are drawn is the config setting
`episode_sampling`:

- `full_length`: every episode has exactly `episode_length` steps, so a start
  must leave room for all of them. The first and last days of the window are
  then visited far less than the middle. On the 577 training steps with 180-step
  episodes, the first step is visited by 0.25% of episodes and the last 60 steps
  by 8% on average, against 45% in the middle, and 178 steps get less than half
  the middle's coverage. The regime next to validation is the least trained on.
- `uniform_coverage` (the prototype config): episodes near either edge are
  shorter, so every step is equally likely to be visited (the first step at 22%
  against 25% in the middle and the last 60 at 98% of the middle). No episode is
  shorter than `dsr_burn_in + 1` steps, so it has at least one rewarded step. On
  the real window 44% of episodes are shorter than 180 steps (mean length 144,
  shortest 21), and `episode_length` is the maximum rather than the exact
  length. Evaluation episodes (validation, baselines) are unaffected: they are
  a single deterministic pass.

The default reward is the
differential Sharpe ratio (Moody and Saffell, 1998), computed from exponentially
weighted moments of net returns with rate `dsr_eta`. The first returns use plain
sample averages and the reward stays zero for the first `dsr_burn_in` steps (20
in the prototype config), and whenever the running variance is at most
`dsr_variance_floor` (1e-8, a daily standard deviation of 0.01%), because it
divides by `variance ** 1.5` and is unusable on a
handful of returns. The `volatility_penalized_return` ablation is the net
return minus `vol_penalty` times the estimated volatility; `vol_penalty` is a
placeholder until the reward variants are compared in task 10. The third
reward, `net_log_return`, is the log of one plus the net return: plain wealth
growth with no risk adjustment, the natural reference for the other two.

**Limitations.** Crypto trades around the clock, so the next open is almost
the same price as the previous close (a median gap of about 0.4 bp for BTC and
1 bp for ETH in the training window). A fill at the next open therefore models
no real execution delay. It guards against look-ahead, and the cost model
carries the realism. The differential-Sharpe reward also uses running moments
that are not in the observation, so it is not a fully observed Markov reward
process.

**Fill-delay sensitivity.** The config setting `fill_delay` (0 in the primary
config) adds that many days between a decision at the close of day *t* and its
fill: 1 fills at the open of day *t+2*, so the order is placed with
information a day old. The environment queues the order (with the slippage
rate known on the decision day, never the fill day), holds the portfolio until
the first order is due, and the baselines, the random policies and the signal
check use the same schedule. The policy's observation shows the weights held,
not the orders waiting to fill, which is acceptable at a delay of 1 and why the
setting is capped at 5. The sensitivity is `configs\proto_fill_delay1.yaml`
(identical to `proto.yaml` except `fill_delay: 1`, kept in step by a test);
it has its own config hash, so its runs are separate ledger trials:

```powershell
python scripts\train_ppo.py --config configs\proto_fill_delay1.yaml --seeds 7 8 9 10 11 12 13 14 15 16
python scripts\export_fold1.py --summary models\prototype\summary_<id>.json --output reports\fold1_fill_delay1
```

Training-window evidence that the assumption matters: the fixed
60-day momentum rule earns +119% (Sharpe 1.07) with next-open fills and +78%
(Sharpe 0.88) with a one-day delay, on the same costs (3 bp slippage). For the
learned policy the sensitivity run (bundle `reports\fold1_fill_delay1`) shows
no dependence on the timing: the median validation Sharpe rises from 0.37 to
0.67, but buy-and-hold BTC rises by the same amount (1.62 to 1.92), so the gap
to it is -1.26 either way, and the other comparisons are unchanged (see
`docs/log.md`). The primary stays at `fill_delay: 0`.

`python scripts\sanity_env.py` plots equity curves for the random and constant
policies on the frozen training window and stops with an error if constant-BTC
differs from buying at the first fill and holding. The plot is written to
`reports\trading_env_sanity.png`.

## Evaluation and baselines

`advisor.execution.execute_trade_step` is the shared close-to-next-open
execution engine used by the environment and the baselines.
`advisor.baselines.buy_and_hold_btc` enters BTC at the first next open and
holds; `monthly_equal_weight` enters 50/50 at the first next open and
rebalances at the first UTC calendar-day open of each month. Two references
complete the table: `buy_and_hold_eth` (the coin the policy did not hold) and
`hold_cash` (zero return; no Sharpe ratio, so it is the floor for return and
drawdown only). All accept the same fee and slippage settings as the
environment and return daily after-cost portfolio results.

**Random-policy null.** A policy that churns as much as a coin flip and earns
no more has learned nothing. `random_policy_draws` runs many random policies
through the same engine, costs and days; each draws one of the four
allocations at random and, on every later day, a fresh one with a switching
probability (otherwise it repeats the previous action). Every run reports two
nulls of 1,000 draws (fixed seed) and the policy's mid rank in each (the share
of random policies it beats, ties counting half):

- `uniform`: a fresh draw every day. This null pays about 25% in costs over 92
  days (turnover near 81), so beating it mostly shows that the policy trades
  less, not that it knows anything.
- `matched_switching`: the switching probability is set from the share of days
  on which the policy changed action, so the null trades about as often. This
  is the meaningful comparison. A rank near 0.5 means the policy is no better
  than a coin flip trading at its own rate.

Ranks are one path of about 92 days and are as weak as every other number on
the slice.

`advisor.eval.calculate_metrics` reports:

- the geometrically annualised return (365-day year);
- the annualised Sharpe ratio (sample standard deviation, zero risk-free rate);
- the Sortino ratio (zero minimum acceptable return, downside RMS over all
  days);
- peak-to-trough maximum drawdown, reported as a non-positive fraction;
- cumulative risky-asset turnover and cumulative costs;
- the fraction of days with risky exposure.

An undefined Sharpe or Sortino ratio (zero variance or downside) is `None`.

`advisor.eval.stats` puts an uncertainty on those numbers, because a Sharpe
ratio over a few months is very noisy:

- `sharpe_standard_error` is the asymptotic standard error that allows for
  skew and fat tails (Mertens, 2002; Lo, 2002, for normal returns), annualised.
  Over 92 days it is about 2.
- `bootstrap_sharpe_interval` is a percentile interval from a seeded circular
  block bootstrap (block length `round(n ** (1/3))` by default).
- `probabilistic_sharpe_ratio` and `deflated_sharpe_ratio` (Bailey and Lopez de
  Prado, 2012, 2014) give the probability that the true Sharpe ratio exceeds a
  benchmark, or the best Sharpe ratio expected from the trials in the ledger
  (the Evaluation Plan's H1b).
- `sharpe_difference_test` is the Ledoit-Wolf (2008) studentised block
  bootstrap test of equal Sharpe ratios (the Evaluation Plan's H1; Holm
  correction across baselines is for the caller). It follows the published
  algorithm and is tested against a loop translation of it and on simulated
  null and alternative data, not against another implementation's output.

Each run reports the cumulative return, Sharpe standard error and 95% interval
of the policy and both baselines, and a Ledoit-Wolf test of the policy against
each baseline, all computed from `validation_daily.csv` with a fixed seed. They
are descriptive: on the first three runs every interval spans zero and the
others' estimates, and no paired p-value is below 0.34.

## Trial ledger

The append-only `ledger.csv` records every prototype trial, including failed and
aborted ones, because all of them count towards the deflated-Sharpe trial
count. It is git-ignored on purpose. Columns: run id, UTC timestamp, git commit
(suffixed `+dirty` when the tree has uncommitted changes, since such a run
cannot be reproduced from its hash alone), config hash, seed, fold, split,
fee, slippage model, trained timesteps, checkpoint, reward, phase, status and
the validation metrics.

- Appends take a file lock so parallel seeds cannot interleave rows or write
  the header twice.
- A `TrialRecord` gets a 32-character hexadecimal run id when it is created, so
  model and report paths can be keyed to it before the row is written.
- A crashed run keeps the latest checkpoint it saved. A run that ends by
  anything other than returning or an `Exception` (for example `SystemExit`)
  is recorded as `aborted`.
- Before each later append the current CSV is copied outside the repository
  (`%LOCALAPPDATA%\Crypto-Financial-Advisor\ledger-backups` on Windows, the
  user data directory elsewhere). If that backup fails, the append is refused.

## Training

```powershell
python scripts\train_ppo.py --config configs\proto.yaml
```

By default this runs three seeds beginning with the configured seed (a smoke
run); pass `--seeds 7 11 13` for three to twenty explicit ones. Results on
project data use at least 10 seeds (see Selection rules). Each run evaluates the
deterministic policy and both baselines on the same validation returns and then
appends its result, or its failure, to `ledger.csv`. The config, scaler,
checkpoints and per-run metrics are saved under `models\prototype`, together
with `validation_daily.csv`: one row per strategy (the policy and each
baseline) and validation day, with the net return, turnover, costs, weights
and, for the policy, the action. It is what equity curves, confidence
intervals, paired tests and the deflated Sharpe ratio are computed from, and
its returns reproduce the reported metrics exactly. 
TensorBoard logs are written to `runs\prototype` (open them with
`tensorboard --logdir runs\prototype`). The command prints the per-seed metrics
and the PPO median and interquartile range.

Everything that shapes a run is in the config, so `config_hash` identifies it:
the PPO hyperparameters, `ppo.n_envs`, `ppo.net_arch` and
`checkpoint_milestones` (none may exceed `total_timesteps`). A 100,000-step run
therefore needs its own config. `config.experiment_hash` is the same hash
without the seed, for grouping the seeds of one experiment.

Stable-Baselines3 PPO produces every reported result. Observations are not
passed through `VecNormalize`: the features are already fold-scaled, and
scaling twice would hide bugs.

The validation callback evaluates the deterministic policy at the start of a
rollout, when `num_timesteps` equals the steps already trained, and once more at
the end of training. Checkpoints are saved at the configured milestones the
same way; each sidecar JSON records the requested milestone and the steps
actually trained.

The callback keeps two tallies of actions, turnover and costs: one over the
whole run and one over the latest rollout. The whole-run tallies are dominated
by the near-random early exploration (training action shares were close to
uniform in the first three runs), so they cannot show how the policy ends. The
latest-rollout tallies feed `policy_collapse` (one action took at least 99% of
the rollout) and the final policy's mean entropy in nats (at most ln 4, about
1.39) is measured on the last rollout's observations. The run also records the
deterministic policy's action shares on the validation days and
`train_minus_validation_sharpe`, the final policy's in-sample Sharpe minus its
validation Sharpe, as an overfitting check. Only the difference is stored; the
in-sample Sharpe is never reported or used to choose anything.

**Validation is descriptive only.** With about 92 days the Sharpe standard
error is roughly 2, so never rank seeds, claim a baseline win or select a
checkpoint from fold-1 validation. Never report or select on in-sample results.

**Evidence bundle.** The model directories, ledger and summary are
git-ignored, so `python scripts\export_fold1.py --summary
models\prototype\summary_<id>.json` copies a batch's evidence to
`reports\fold1`: the summary, the full ledger (older trials included, since
they all count), and per run the metrics, `validation_daily.csv`, config and
scaler. `manifest.json` records the commit, the experiment hash, the frozen
snapshot's hash, the hash of each policy file (the weights are hashed, not
copied), the lock file's hash, the package versions and a SHA-256 for every
copied file (line endings read as LF, so a checkout on another platform
verifies). Export refuses a batch with failed seeds, runs missing from the
ledger or sharing no experiment hash, runs from more than one commit, or runs
from uncommitted code (`+dirty`, unless `--allow-dirty`), and never writes
into a non-empty directory. The batch for a reported result must therefore be
run from a clean, committed (and tagged) tree. `experiment_hash` is in each
`metrics.json` and the bundle; the ledger header is unchanged.

**Learning curves.** The curves a learning-curve figure needs (validation
Sharpe every 5,000 steps, reward, entropy, turnover, action shares and so on)
are written to TensorBoard event files, which are git-ignored.
`python scripts\export_learning_curves.py --summary reports\fold1\summary.json
--output reports\fold1\learning_curves.csv` reads them into one tidy CSV
(`run_id, seed, tag, step, value`, about 11,600 rows for ten seeds; the
machine-dependent `time/fps` is dropped) and writes
`learning_curves.provenance.json` beside it, with the hash of every event file
it came from, of the summary and of the CSV. Two checks tie the curves to the
runs: each must end at the run's trained steps, and the final validation Sharpe
must equal the recorded one to float32 precision (both held for all 20 runs).
It never overwrites an existing file. `curve_quantiles` in
`advisor.training.curves` gives the median and interquartile band across seeds
at each step, which is what the report's figure shows (no seed singled out). The
CSV is derived data, committed beside each bundle (`reports\fold1` and
`reports\fold1_fill_delay1`) but not listed in its manifest, which was written
at the clean commit the runs came from.

## Selection rules

**Status: confirmed by the owner on 25/11/2026. A later change must be logged
as a deviation, with its reason, before the run it affects.** A rule written
before a run is what makes a choice a decision rather than a search through
researcher degrees of freedom.

- **Starting values.** The PPO hyper-parameters, reward settings, episode
  settings and training budget are those of `configs\proto.yaml`. They change
  only through a logged trial.
- **Mechanism questions use no project data.** Whether a reward captures a
  planted signal, how fast a policy overfits and how a hyper-parameter changes
  that are answered on the synthetic planted-signal and pure-noise markets
  (`scripts\synthetic_learning_check.py`; its `--reward` option accepts
  `net_log_return`). The criterion is fixed before the run: the median
  out-of-sample Sharpe on fresh segments over at least 5 seeds, with the
  train-minus-out-of-sample gap reported beside it.
- **Choices on project data** (reward variant, overtrading mechanism,
  hyper-parameters) use one rule: the variant with the higher median
  validation Sharpe, over at least 10 seeds, pooled across the development
  folds defined below. If the two pooled medians differ by less than their
  bootstrap interval, keep the default. Fold-1 validation (92 days, Sharpe
  standard error about 2) never selects anything.
- **Seeds and trials.** At least 10 seeds per configuration; the headline is
  the median with a bootstrap interval, never the best seed. Every
  configuration and seed is a ledger trial, and `experiment_hash` groups the
  seeds of one configuration for the deflated Sharpe ratio's trial count.

**Which blocks may select: a development period (decided 25/11/2026).** In the
rolling protocol the validation slice of fold *k+1* is the test block of fold
*k* (the window rolls forward by 3 months, which is the length of both), so
pooling validation Sharpe over several folds reads test blocks, and "the reward
variant is set before any test block is opened" cannot hold as the Evaluation
Plan words it. The owner chose to treat the first four folds as a development
period:

- **Development data** is everything before 17 August 2020. Folds 1 to 4 are
  the development folds; their validation slices and test blocks are the five
  consecutive 3-month blocks from 17 May 2019 to 17 August 2020 (about 15
  months), and may be read to choose the reward variant, the overtrading
  mechanism and the hyper-parameters, by the rule above.
- **The sealed out-of-sample path** stitches the test blocks from fold 5
  onwards, starting on 17 August 2020 (about 24 folds, six years, against
  about 28 folds and seven years in the Plan). No choice is made from any of
  it. Its Sharpe standard error is about 0.41 a year, against about 0.38 for
  the Plan's length (the earlier figure of 0.35 was a little low).
- **Walk-forward is unaffected.** Inside the sealed period each fold still
  trains, scales and tunes on data before its own test block, as every
  walk-forward does; what is closed is choosing design questions from the
  sealed blocks. Fold 5's validation slice (17 May to 17 August 2020) is
  development data, so no sealed block is read to select anything.
- **Code consequence.** The prototype phase still refuses every date on or
  after the prototype's `test_start` (17 August 2019), because the prototype
  uses fold 1 only. `DataWindow` now also has a `development` phase whose
  boundary is the constant `SEALED_PATH_START` (17 August 2020), whatever
  the config's `test_start` says, so folds 1 to 4 can be read but the sealed
  path cannot. Only `full_evaluation` reads past it. `ExperimentConfig`
  still accepts only `prototype`; allowing `development` is part of tasks 9
  and 10.

**Proposed amendment wording for the Evaluation Plan** (the .docx is left as
submitted; apply or cite this, and log it as a deviation):

> Amendment 1 (25 November 2026). Folds 1 to 4 (test blocks August 2019 to
> August 2020) form a development period. Design choices (reward variant,
> overtrading mechanism, hyperparameters) are made from data before 17 August
> 2020 only, by the median validation Sharpe over at least 10 seeds, keeping
> the default unless the pooled medians differ by more than their bootstrap
> interval. The out-of-sample path on which RQ1 is judged joins the test blocks
> from fold 5 (17 August 2020), about 24 folds or six years, and is not used
> for any choice. This replaces "first test block starts around Aug 2019 so
> about 7 years (roughly 28 folds)" and "the reward variant ... is set before
> any test block is opened".

The two rejected options were to select only on the prototype window using
short inner folds, and to select nothing and report the ablations as
descriptive.

**Overtrading mechanism (declared, not implemented).** The policy turned over
about 0.65 a day in training at about 38 bp a unit, while the only signal the
signal check found lives at a 60-day horizon (a fixed momentum rule trades
about 0.11 a day). The candidates are examined in this order, each added as a
config field only when task 10 starts (a default of no effect keeps current
runs unchanged):

1. A turnover penalty in the reward, `-lambda * turnover`, with lambda in
   {0, 5, 10, 20} bp per unit of turnover.
2. A minimum holding period of 5 days (action persistence), only if the best
   penalty still leaves the policy trading more than twice the momentum rule's
   rate.
3. Added 27/11/2026, before any development-fold run: a switching margin.
   The deterministic policy takes the most likely action even when it leads
   by a point (seed 7 on 1 August 2019: cash 36%, BTC 35%), so small input
   changes flip the advice and the holding. With a margin m the policy keeps
   its current action unless another is more likely by at least m, with m
   in {0, 0.05, 0.10} (0.10 is the advisor's close-call threshold). It is an
   evaluation-time rule, applied to the same trained policies, so it costs
   no training; it is judged by the same rule, after the turnover penalty.

Both are judged by the choices rule above, with turnover, costs and the
matched-switching null rank reported beside the Sharpe ratio. The plain
`net_log_return` reward is the natural ablation of the differential Sharpe
reward: if risk adjustment cannot beat plain growth on the synthetic bed, there
is no reason to keep it.

### Decisions fixed before the development folds (27/11/2026)

Recorded after the fold-1 batch and before any development-fold run, so none
of them can be fitted to the sealed path.

- **Which "PPO" H1 and H1b test.** The probability-averaged seed ensemble
  (`advisor.advice.SeedEnsemble`): each day the seeds' action probabilities
  are averaged and the most likely action is taken. It is one policy a user
  could follow; the median seed changes from day to day and an average of
  the seeds' returns is not something one advisor earns. Seed spread is
  still reported as a median and interval over the individual seeds, and
  the deflated Sharpe ratio still counts every seed as a trial.
- **H1 is one-sided.** The hypothesis is that PPO's Sharpe ratio exceeds
  each baseline's, so the Ledoit-Wolf test is run with
  `alternative="greater"` and Holm-corrected across the three baselines
  (buy-and-hold BTC, equal weight, momentum). The fold-1 per-seed tests
  were two-sided and Holm-corrected across all 30 seed-baseline pairs;
  they are descriptive.
- **What a null result can rule out.** From fold 1, the median standard
  error of the policy-minus-BTC Sharpe difference is 1.32 over 92 days;
  rescaled to the sealed path's six years it is about 0.27, so the sealed
  test detects an annualised Sharpe edge of about 0.80 with 80% power
  after Holm (0.67 for a single test). A smaller true edge would usually
  go undetected, and the report says "not shown" rather than "shown not to
  work". `scripts/fold1_diagnostics.py` recomputes this
  (`reports/fold1_diagnostics.json`); it assumes the sealed period behaves
  like fold 1 and is a planning figure.
- **Exposure-matched reference.** Every run is also compared with a
  monthly-rebalanced static mix of its own average BTC and ETH weights
  (`monthly_static_mix`), which has the same average exposure and no
  timing. On fold 1 the median seed's Sharpe ratio is 0.37 against 0.18
  for its matched mix, but only 4 of 10 seeds beat their own mix and the
  median per-seed gap is -0.15: the large gap to buy-and-hold BTC (1.62)
  comes mostly from holding cash and ETH in a rising BTC market, not from
  poor timing, and there is no evidence of timing skill either.
- **Per-coin explanation concepts.** The four concepts were shared by both
  coins, so resetting "trading activity" reset BTC's and ETH's volume while
  the text described only the coins in the advice. On seed 7's 1 August
  2019 advice the stated reason, "BTC's trading volume is lower", came
  entirely from ETH's volume: resetting ETH's lowers the cash probability
  by 0.31, while resetting BTC's alone raises it by 0.09. The
  advisor now uses seven concepts, the three market themes per coin plus
  the holding, so a reason names exactly the features its check reset.
- **Exact Shapley values.** With seven groups all 128 coalitions are one
  batched policy call, so `advisor.advice.shapley` computes exact grouped
  Shapley values in under a millisecond a day; KernelSHAP over the same
  coalitions agrees to 2e-8 and is kept only as an optional cross-check.
  The 3.3 s a day measured on 16/11 was KernelSHAP's overhead, so
  explanation latency is no longer a risk for the five-second budget.
- **Faithfulness check, not circular.** The deletion test in the
  Evaluation Plan ranks concepts by Shapley value and removes the top one by
  replacing it with draws from the training rows (a different perturbation
  from the mean replacement behind the ranking), so passing it is not
  guaranteed by construction. Direction consistency is checked against the
  Shapley sign, not assumed from the template.
- **Hyper-parameter tuning (added 6/12/2026).** Only the learning rate
  (1e-4 or 3e-4) and the entropy coefficient (0, 0.01 or 0.03) are tuned:
  they govern how fast and how widely the policy explores, and with about
  580 training days per fold a wider search would mostly fit noise. The six
  combinations are tried after the reward variant and the overtrading
  control are fixed, with ten seeds on each development fold (240 runs),
  and chosen by the selection rule above; if none beats the defaults by
  more than its bootstrap interval, the defaults stay. Every combination is
  a trial in the ledger and counts in the deflated Sharpe ratio. All other
  PPO settings stay at `configs/proto.yaml` (Preliminary Report, Table J.1).
- **Timing assumption.** Binance daily bars close at 00:00 UTC, the same
  instant the next bar opens, so the primary next-open fill is
  instantaneous execution at the close. The one-day delay (open of t+2) is
  the pessimistic bound; both are reported, and an intermediate delay of a
  few hours needs hourly bars, which the project does not hold.

## Diagnostics

All three are synthetic or optional and are never a source of reported results.

- **Shapley smoke test**: `python scripts\shap_smoke.py --config
  configs\proto.yaml --model demo\fold1_seed7_policy.zip` computes exact
  grouped Shapley values of the action probabilities for the first five
  fold-1 validation decisions, over the seven per-coin concepts (each coin's
  recent trend, volatility and trading activity, and the current holding).
  It reports runtime only; the values are not interpreted or used to select
  a policy. With `pip install -e ".[explain]"` it also runs KernelSHAP and
  reports the largest difference (2e-8 on seed 7). **Latency:** the exact
  values take about 0.4 ms per decision, against the Project Design
  Document's under-5-seconds budget for a recommendation with its
  explanation and LLM rephrasing. The 3.3 s measured on 16/11 was
  KernelSHAP's own overhead, not policy calls, so explanation latency is no
  longer a risk.
- **Scratch-PPO cross-check** (`python scripts\ppo_crosscheck.py --output
  reports\ppo_crosscheck.json`): compares paired seeds 7, 8 and 9 on
  planted-signal and pure-noise markets with the fixed PPO configuration
  (10,000 requested steps each). It checks that the from-scratch implementation
  matches SB3; it does not feed any reported number. **Outcome:** the two
  implementations agree exactly (all six paired runs identical), and the
  planted-signal rule passed. The pure-noise rule, whose bound was fixed
  before the run, **was not met**: both medians were -1.59 against a bound of
  plus or minus 0.5. That bound is left as written; the cross-check is recorded
  as an implementation match with an unmet behavioural criterion. A replay of
  the pure-noise runs (not saved) points to costs as the cause, not a learning
  fault: with the cross-check's costs the median was -1.59 (reproduced
  exactly), at 3 bp slippage -0.80, with fees only -0.69 and with no costs
  -0.32. The bound ignored costs, and the policy trades heavily on noise
  (about 0.4 of the portfolio a day), the behaviour the overtrading mechanism
  declared above is meant to address. Three seeds cannot separate -0.3 from
  zero, so this is a diagnosis, not a pass.
- **Synthetic learning check** (`python scripts\synthetic_learning_check.py
  --timesteps 10000 --seeds 11 12 13`): trains SB3 PPO on separate
  planted-signal and pure-noise markets, fits each scaler on its synthetic
  training segment only, and reports in-sample and fresh-segment metrics. It
  never reads the frozen snapshot and never creates ledger trials. Add
  `--reward volatility_penalized_return --timesteps 1024 --seeds 7
  --oos-segments 1` for the one-seed reward-variant smoke test.
