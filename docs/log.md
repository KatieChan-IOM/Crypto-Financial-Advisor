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
- Open: real spread data for validating the slippage level; the `vol_penalty` value (task 10); optional fill-at-open-t+2 sensitivity. The DSR running mean and second moment remain outside the observation and must be discussed as a partial-observability limitation.
