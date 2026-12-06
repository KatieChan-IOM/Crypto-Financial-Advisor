# Fold-1 rerun on a second PC (6 December 2026)

A reproducibility check, not reported evidence. Every number in the
Preliminary Report comes from the original bundle in `reports/fold1`.

The ten fold-1 seeds (7 to 16) were retrained on a second Windows PC at tag
`fold1-prototype-v1` with `configs/proto.yaml`, in a separate checkout of the
tag so the repository's own ledger gained no duplicate trials
(`retrain_fold1.cmd`). `summary.json` and `ledger.csv` are that run's outputs.

| | Reported (`reports/fold1`) | This rerun |
|---|---|---|
| Seeds 10 and 11, validation Sharpe | −0.24, −0.40 | −0.24, −0.40 (identical) |
| Seed 7, validation Sharpe | 0.60 | 1.07 |
| Median validation Sharpe | 0.37 | 0.38 |
| Seeds with a positive Sharpe | 6 of 10 | 7 of 10 |
| Buy-and-hold BTC Sharpe | 1.62 | 1.62 |

The code is seeded and uses deterministic PyTorch algorithms, and the test
suite checks that seeding, the environment and a PPO update repeat exactly on
one machine. Across machines, PyTorch's CPU arithmetic can differ in the last
digits and training amplifies this for some seeds, so individual seeds change
while the conclusions do not (Preliminary Report, Appendix I).
