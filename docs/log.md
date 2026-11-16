# Iteration log

## Week 1 & 2 (5/10/2026 to 18/10/2026)
- Done: chose Financial Advisor Bot from project template, set up repo skeleton
- Decided: crypto focus, because of my own interests and will be different to normal stocks
- Issues: none yet
- Next: Week 2 - critique previous work and prepare the pitch video

## Week 3 & 4 (19/10/2026 to 1/11/2026)
- critique previous work
- Ethics Checklist
- Project Pitch

## Week 5 & 6 (2/11/2026 to 15/11/2026)
- Background Research
- Literature Review

## Week 7 & 8 (16/11/2026 to 29/11/2026)
- Project Design Doc
- Work Plan (Gantt Chart)
- evaluation plan

## Week 9 (30/11/2026 to 6/12/2026)
- Prototyping main feature

## Week 10 (7/12/2026 to 13/12/2026)
- Preliminary Report Write up

## Decisions and issues (prototype)
- 14/11/2026, cost function: the first Corwin–Schultz implementation used an invented formula, and a failing test was loosened instead of investigated. It was caught in review, rewritten from the paper and tested against an independent scalar transcription. Lesson: investigate a failing test before changing it.
- 14/11/2026, turnover convention: risky assets only, so cash → 100% BTC has turnover 1.0 (one entry fee). Slippage is charged per asset using that asset's own spread.
- 14/11/2026, slippage: flooring each daily spread estimate at zero before averaging inflated it about 3× (BTC half-spread ≈ 81 bps against ≈ 26 bps when unclipped daily estimates are averaged over 30 days first). Primary model is the 30-day smoothed estimate; a 5 bps fixed model is the optimistic bound and window 1 is the stress case. Chosen from the estimator's own behaviour before any validation result. Limitation: no real order-book data for 2017–19, so the level is unverified.
- 14/11/2026, data: the first snapshot (714 bars) is a strict prefix of revision 2 (730 bars, identical prices on all overlapping rows). The config now pins `snapshot_file`, so its hash identifies the exact data.
- 14/11/2026, config checks: `train_start` must be at least 60 days after `data_start`, and `slippage_window` must be at most the 60-day warm-up, otherwise training rows would hold undefined values.
- 14/11/2026, ledger: appends are serialised with a file lock (parallel seeds are planned) and git revisions carry a `+dirty` flag.
- 14/11/2026, features, observations for the report: on the training window `btc_volume_change` has excess kurtosis 4.5 and reaches 7.3 standard deviations. The validation window sits 1.1 training standard deviations above the training mean on `btc_ret_60d`, a regime difference to discuss as a limitation.

- 15/11/2026, environment review: the first environment passed its tests, but a review that measured it on training data found four defects. (1) The differential Sharpe reward started its moving averages at the first return, so its variance was almost zero and rewards reached 1e8 (std about 8e4). Fixed with sample-average moments for the first returns and a 20-step burn-in; rewards now have std about 1 and a maximum near 28. The burn-in length was chosen from reward scale on training returns only, after comparing 0, 10 and 20. (2) Random starts were drawn over the whole window, so a third of episodes were shorter than `episode_length`; starts are now limited to leave a full episode. (3) The window end was reported as `terminated`; there is no terminal state, so episodes now end by truncation. (4) `episode_length` and the volatility-penalty weight were not in the config, so the config hash did not identify a run, and the penalty reused `dsr_eta`. Both are now config fields and the environment is built with `CryptoAllocEnv.from_config`. `vol_penalty: 0.01` keeps the previous effective value and is a placeholder until task 10. Lesson: passing tests are not enough; look at the scale of the values the tests do not assert on.
- 15/11/2026, environment limitation: next-open and previous-close prices differ by a median of about 0.4 bp (BTC) and 1 bp (ETH) on this data, so a next-open fill models no real execution delay. A one-day-delay sensitivity (fill at open t+2) would test this.
- 15/11/2026, feature tails: fitted z-scores on the training interval only. `btc_volume_change` reached 7.224σ and `eth_volume_change` 5.725σ (one observation each above 5σ); the other ten features had no training values above 5σ. Decision: do not clip in the prototype. A ±5σ cap would affect only two observations, and this training-only evidence does not justify choosing a threshold; keep standardised inputs intact and revisit only via a pre-specified training sensitivity.
- 15/11/2026, Phase 3b: extracted one drift/fill/cost/intraday calculation used by the environment and both baselines; added after-cost annualised metrics and monthly equal-weight rebalancing; extended ledger metadata and created run IDs at record construction. Added an optional synthetic PPO check using planted-signal and noise markets with training-only scalers. No frozen project data was used for a PPO trial.
- 15/11/2026, training budget: set `total_timesteps` to 50,000 for the first prototype run. Synthetic runs showed in-sample Sharpe continuing to rise at 200,000 steps while out-of-sample performance peaked earlier; 50,000 is a conservative predeclared budget, not evidence that it is optimal. A 100,000-step checkpoint requires a separately configured run and config hash. No real-data training has started.
- 16/11/2026, Phase 4 prototype: added the one-command SB3 runner, fold-1 validation evaluator, shared-cost buy-and-hold and monthly equal-weight baselines, TensorBoard diagnostics, model/scaler/config/metrics artefacts, and crash-aware ledger writes. The runner defaults to seeds 7, 8 and 9; the prototype DataWindow still rejects the test block. CI checks passed (111 tests and Ruff).
- 16/11/2026, first fold-1 validation runs: seeds 7, 8 and 9 each completed 50,176 environment steps and saved the predeclared 50,000 checkpoint. Validation Sharpe values were 0.736, -0.095 and 1.350 (median 0.736, IQR [0.320, 1.043]); annualised return median was 31.4% (IQR [6.4%, 71.3%]). Buy-and-hold BTC and monthly equal-weight Sharpe were 1.618 and 0.301. With only 92 validation returns and Sharpe standard error about 2, these values are descriptive only; no ranking or baseline-win claim is supported. Policy validation turnover ranged from 16.0 to 47.1 versus 1.22 for monthly equal-weight, and training turnover averaged 0.65–0.68/day with costs of 25.3–26.6 bps/day. This flags overtrading/costs for the next iteration. No in-sample Sharpe was calculated or reported.
- 16/11/2026, reward smoke test: the volatility-penalised reward completed a 1,024-step synthetic check on one seed; this used no project data and was not a ledger trial.
- 16/11/2026, SHAP smoke test: added a pinned optional SHAP extra and a grouped KernelSHAP runner for action probabilities. On seed 7's saved policy, the first five consecutive fold-1 validation observations ran successfully; each output had shape (1 sample, 4 groups, 4 actions). Explanation computation took 16.641 seconds total (3.328 seconds/day), excluding snapshot/model loading. The baseline uses training-mean scaled market features and initial all-cash holdings. This checks execution and runtime only; no SHAP values were interpreted, and the test block was not accessed.
- 16/11/2026, PPO scratch cross-check (4.11): recorded the 4-hour implementation/debugging and 30-minute experiment budgets, paired seeds 7–9, 10,000 requested steps per run, and acceptance rule before comparisons. The first comparisons exposed implementation mismatches; after aligning SB3's Tanh networks, value-loss coefficient, env-major rollout order and RNG streams, a four-environment update matched SB3 within 1e-6. In the final six paired synthetic runs, all scratch and SB3 run outputs matched exactly (10,240 actual steps each); the run took 113 seconds. The planted-signal criterion passed (median OOS Sharpe 1.674 for both). The pure-noise rule did not fully pass because both implementations had median OOS Sharpe -1.591, outside the predeclared ±0.5 bound; their median train-minus-OOS gaps were identical at 1.430. This is a failure of the predeclared noise-performance condition, not an implementation disagreement; no criterion was changed after observing results. Full output: `reports/ppo_crosscheck.json`. Synthetic-only; never a source of reported results.
- 16/11/2026, config: the training setup that was hard-coded in the scripts is now in the config, so the hash identifies it: `ppo.n_envs` (4), `ppo.net_arch` ([64, 64]) and `checkpoint_milestones` ([25000, 50000]). The values are unchanged, so the first three fold-1 validation runs (seeds 7, 8 and 9) used the same setup, but their ledger rows keep the hashes from the earlier config schema (starting 5fc000f9, 95958a50 and 4633f1bd) and new runs get a different hash for the same setup. Those rows stay valid and count towards the trial total. `ExperimentConfig.experiment_hash` is the same hash without the seed, so the seeds of one experiment can be grouped; it is not stored in the ledger yet. The environment sizes (observation 15, 4 actions) are now `OBSERVATION_SIZE` and `ACTION_COUNT` in `advisor.env`.
- Open: real spread data for validating the slippage level; the `vol_penalty` value (task 10); optional fill-at-open-t+2 sensitivity. The DSR running mean and second moment remain outside the observation and must be discussed as a partial-observability limitation.
