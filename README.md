# Crypto Advisor Bot

Research prototype for active cryptocurrency portfolio management.

## Aim

To design, build and evaluate an advisor bot for active crypto portfolio
management that non-technical users can easily interact with, and to test
whether its recommendations improve on simple baselines.

## Status

The Phase 1–4 prototype is implemented: frozen data snapshots, features, the
cost model, the trading environment, evaluation and baselines, the trial ledger,
a command-line advisor (`scripts/advise.py`) and the fold-1 PPO pipeline (10 seeds, statistics, null baselines and cost
scenarios; the evidence is in [reports/fold1](reports/fold1), with a one-day
fill-delay sensitivity in [reports/fold1_fill_delay1](reports/fold1_fill_delay1)), plus the
exact grouped-Shapley smoke test (with an optional KernelSHAP cross-check),
fold-1 diagnostics (an exposure-matched reference and the sealed test's power,
in [reports/fold1_diagnostics.json](reports/fold1_diagnostics.json)) and the
scratch-PPO cross-check. Fold-1 validation results
are descriptive only (see [methods](docs/methods.md#training)). Later phases
(walk-forward evaluation, reward ablation, the advisor interface) have not
started.

## Documentation

- [Architecture](docs/architecture.md): data flow, module map, invariants and
  where to change things
- [Methods and design decisions](docs/methods.md): data handling, features,
  cost model, environment, metrics, ledger and training, with their limitations
- [Iteration log](docs/log.md): dated decisions and review findings
- [Project Design Document](docs/Project%20Design%20Document.docx) and
  [Evaluation Plan](docs/Evaluation%20Plan.docx)

## Run with Docker (no Python 3.15 needed)

The quickest way to check the project is Docker, which installs Python 3.15
and the exact package versions in `requirements-lock.txt` inside an image. The
frozen data snapshot is in the repository, so nothing is downloaded at run
time. Build from a git clone, not a zip download: training records the code's
commit in the trial ledger. From the repository root:

```sh
docker build -t crypto-advisor .
docker run --rm crypto-advisor
```

The second command runs the full check suite (Ruff, mypy and the tests with
coverage). To run anything else, add the command; for example, a three-seed
fold-1 training run (a few minutes on a laptop CPU) with its models and
TensorBoard logs saved to the host:

```sh
docker run --rm -v "${PWD}/models:/app/models" -v "${PWD}/runs:/app/runs" crypto-advisor python scripts/train_ppo.py --config configs/proto.yaml
```

`${PWD}` works in both PowerShell and bash. Without the `-v` options the
outputs stay inside the container and are removed with it, as is the ledger
it appends to. The committed evidence for the reported results is in
`reports/` and needs no rerun. `docker run --rm -it crypto-advisor bash` opens
a shell in the environment. Continuous integration builds the image on every
push and runs a quick smoke check inside it (dependency consistency, imports
and config loading); the full checks run in the main CI job.

## Setup

Requires Python 3.15 (or use Docker). From the repository root, create and activate a virtual
environment, then install the project and development tools:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYYAML_FORCE_LIBYAML = "0"
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"
Remove-Item Env:PYYAML_FORCE_LIBYAML
```

The PyTorch dependency is pinned to its CPU-only wheel. The environment
variable selects PyYAML's pure-Python implementation on Windows, where PyYAML
does not yet publish a Python 3.15 wheel (set it for the lock-file install
below as well). To reproduce the exact environment the results were produced
with, including every transitive package, install the lock file instead, then
the project without dependencies:

```powershell
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
```

The lock file was generated on Windows with Python 3.15.2; the main
continuous integration job installs from `pyproject.toml`, and the Docker job
installs the lock file on Linux. Run
the checks from the repository root:

```powershell
ruff check .
ruff format --check src tests scripts
mypy
pytest -q --cov=advisor --cov-fail-under=85
```

Install the optional SHAP dependency to run the KernelSHAP cross-check (the
Shapley values themselves need no extra package):

```powershell
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[explain]"
```

## Run

Fetch the configured historical snapshot once:

```powershell
python scripts\fetch_snapshot.py
```

Run the fold-1 PPO prototype from the frozen snapshot:

```powershell
python scripts\train_ppo.py --config configs\proto.yaml
```

By default, three seeds are run (a smoke run). Select explicit seeds, three to
twenty, with `--seeds 7 11 13`; results on project data use at least 10, for
example `--seeds 7 8 9 10 11 12 13 14 15 16`. Model, scaler, config and metric
artefacts are written under `models\prototype`; TensorBoard logs are written
under `runs\prototype`, and trial results are appended to the ignored
`ledger.csv`.
Before each later ledger append, the previous CSV is backed up outside the
repository under `%LOCALAPPDATA%\Crypto-Financial-Advisor\ledger-backups`
(or the platform's user data directory).

Those folders and the ledger are git-ignored, so to keep the evidence behind a
batch, export it from a clean commit (the ledger records the commit, and a
`+dirty` suffix means uncommitted code):

```powershell
python scripts\export_fold1.py --summary models\prototype\summary_<id>.json
```

This writes `reports\fold1` (committed): the summary, the full ledger, each
run's metrics, per-day validation returns, config and scaler, and a manifest
with the commit, experiment hash, snapshot and policy hashes and package
versions. It refuses failed, mixed-commit or `+dirty` batches and never
overwrites an existing bundle.

The learning curves live in the git-ignored TensorBoard logs, so export them
beside the bundle (once per batch, while the `runs\prototype` logs still exist):

```powershell
python scripts\export_learning_curves.py --summary reports\fold1\summary.json --output reports\fold1\learning_curves.csv
```

The fill-timing sensitivity uses `configs\proto_fill_delay1.yaml` (the same as
`proto.yaml` but with every order filled a day later). Run it the same way,
with its own bundle directory, for example
`python scripts\export_fold1.py --summary models\prototype\summary_<id>.json --output reports\fold1_fill_delay1`.

Ask a saved policy for one day's advice (any fold-1 validation decision day,
16 May to 15 August 2019; the sealed test period is refused). It prints the
recommendation against the next most likely alternative, up to two reasons
(each naming one coin's trend, volatility or volume, or the holding), the
holding it starts from, the track record so far against buy-and-hold BTC and
the risk warning; add `--json` for the same advice as JSON. The seed-7 policy
is committed in [demo](demo/README.md), so this works straight after cloning:

```powershell
python scripts\advise.py --model demo\fold1_seed7_policy.zip --date 2019-08-01
```

Any trained run works the same way with
`--model models\prototype\<run-id>\final_policy.zip`.

Other useful commands:

```powershell
python scripts\sanity_env.py
python scripts\signal_check.py
python scripts\calibrate_slippage.py
python scripts\synthetic_learning_check.py --timesteps 10000 --seeds 11 12 13
python scripts\ppo_crosscheck.py --output reports\ppo_crosscheck.json
python scripts\shap_smoke.py --config configs\proto.yaml --model demo\fold1_seed7_policy.zip
python scripts\fold1_diagnostics.py > reports\fold1_diagnostics.json
tensorboard --logdir runs\prototype
```

The synthetic checks are diagnostics only. Stable-Baselines3 is the source of
all reported PPO results; the from-scratch implementation is used only for
the optional correctness cross-check.

## Structure

- `src/advisor/`: data, features, costs, environment, training, evaluation,
  baselines, ledger, the advisor, exploratory analysis and optional PPO
  cross-check
- `tests/`: automated tests
- `configs/`: typed experiment configuration inputs
- `scripts/`: runnable experiment commands
- `notebooks/`: exploratory analysis
- `data/snapshots/`: selected frozen market snapshots and their manifest
- `docs/`: architecture, methods, design documents and iteration log

## CI

[![CI](https://github.com/KatieChan-IOM/Crypto-Financial-Advisor/actions/workflows/ci.yml/badge.svg)](https://github.com/KatieChan-IOM/Crypto-Financial-Advisor/actions/workflows/ci.yml)
