7# Iteration log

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
- 14/11/2026, features, observations for the report: on the training window `btc_volume_change` has excess kurtosis 4.5 and reaches 7.3 standard deviations, so tail handling (for example clipping z-scores) is an open decision, not yet made. The validation window sits 1.1 training standard deviations above the training mean on `btc_ret_60d`, a regime difference to discuss as a limitation.
- Open: real spread data for validating the slippage level; a decision on feature clipping.

