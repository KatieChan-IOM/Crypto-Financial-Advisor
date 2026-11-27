# Demo policy

`fold1_seed7_policy.zip` is the seed-7 policy from the primary fold-1 batch
(run `ccf04c8c434c4d67bc8a5ae85428540f`, tag `fold1-prototype-v1`), committed
so the command-line advisor can be tried without training first. Its SHA-256,
`f6e4cc87bfc282ea0adda0bd895472f7b3ac651fec4927f09b829bc51c565795`, is the
`final_policy_sha256` recorded for that run in `reports/fold1/manifest.json`.

```powershell
python scripts\advise.py --model demo\fold1_seed7_policy.zip --date 2019-08-01
```

It is the policy behind Figure 4.2 of the Preliminary Report. It is a
demonstration only.
