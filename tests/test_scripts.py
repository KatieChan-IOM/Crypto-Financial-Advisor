"""Tests for the sanity_env and synthetic_learning_check scripts.

The sanity-run test works out the expected buy-and-hold equity by hand from a
five-day market. The synthetic-check tests replace its slow per-seed trial with
a recorder (the trials fixture), so they check how options turn into
trials and into the report without training anything.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from advisor.config import load_config
from scripts import sanity_env, synthetic_learning_check
from tests.helpers import daily_index, market_frame, ohlc

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "proto.yaml"


def _btc_market() -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Five days of BTC and the first four, which are the decision days.

    ETH repeats the BTC bars, since only BTC is checked. The fifth day only
    supplies the fill for the last decision. Opens and closes rise by 2 a day,
    so the prices needed below can be read off by hand.
    """
    index = daily_index(5)
    btc = ohlc(
        [100.0, 102.0, 104.0, 106.0, 108.0],
        [101.0, 103.0, 105.0, 107.0, 109.0],
    )
    return market_frame(index, btc, btc), index[:4]


def test_constant_btc_must_equal_buy_and_hold_after_the_entry_cost(
    capsys: pytest.CaptureFixture[str],
):
    """Constant-BTC equity equal to buy-and-hold, net of entry cost, passes.

    A position that never trades again pays only its entry fee and slippage,
    so the sanity run can compare it exactly with buy-and-hold.
    """
    market, decision_days = _btc_market()
    # Filled at the open of day 2 (102), marked at the close of day 4 (107).
    expected = 107.0 / 102.0 * (1 - 0.001)

    sanity_env._check_buy_and_hold(expected, market, decision_days, 0.001)

    assert "equals buy-and-hold" in capsys.readouterr().out


@pytest.mark.parametrize(
    "final_equity",
    [
        107.0 / 102.0 * (1 - 0.001) * (1 + 1e-6),
        # Ignoring the entry cost is also a mismatch.
        107.0 / 102.0,
    ],
)
def test_a_constant_btc_mismatch_stops_the_sanity_run(final_equity: float):
    """A constant-BTC curve that differs from buy-and-hold stops the run.

    The cases are final equities to reject: one off by a relative 1e-6, far
    above the check's tolerance, and one that ignores the entry cost.
    SystemExit stops the script before it writes a plot.
    """
    market, decision_days = _btc_market()

    with pytest.raises(SystemExit, match="does not match buy-and-hold"):
        sanity_env._check_buy_and_hold(
            final_equity, market, decision_days, 0.001
        )


@pytest.fixture
def trials(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Replace the slow trial with a recorder of its arguments.

    _run_trial trains SB3 on a synthetic market; this stand-in only notes
    the arguments the script chose and returns a minimal result, so the
    report can still be built. Returns the list of recorded calls.
    """
    calls: list[tuple] = []

    def record(config, scenario, signal, seed, timesteps, oos_segments):
        """Note one trial's arguments and return a stub result."""
        calls.append(
            (
                config.reward,
                scenario,
                signal,
                seed,
                timesteps,
                oos_segments,
            )
        )
        return {"scenario": scenario, "seed": seed}

    # Patched on the script module, where main looks _run_trial up.
    monkeypatch.setattr(synthetic_learning_check, "_run_trial", record)
    return calls


def test_synthetic_check_runs_both_scenarios_for_every_seed(
    trials: list[tuple],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Every seed is run for the planted-signal then the pure-noise scenario.

    The command-line options reach each trial, and the saved report cites the
    requested budget and the hash of the config with the reward override.
    Its notice says the run is not a project-data trial, so it never reads as
    a ledger entry.
    """
    output = tmp_path / "nested" / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "synthetic_learning_check",
            "--timesteps",
            "64",
            "--seeds",
            "1",
            "2",
            "--oos-segments",
            "2",
            "--reward",
            "volatility_penalized_return",
            "--output",
            str(output),
        ],
    )

    synthetic_learning_check.main()

    reward = "volatility_penalized_return"
    assert trials == [
        (reward, "planted_signal", 0.3, 1, 64, 2),
        (reward, "planted_signal", 0.3, 2, 64, 2),
        (reward, "pure_noise", 0.0, 1, 64, 2),
        (reward, "pure_noise", 0.0, 2, 64, 2),
    ]
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["requested_timesteps"] == 64
    assert report["reward"] == reward
    # The reward override is part of the hashed config the report cites.
    assert report["config_hash"] == (
        replace(load_config(CONFIG_PATH), reward=reward).config_hash
    )
    assert [result["scenario"] for result in report["results"]] == [
        "planted_signal",
        "planted_signal",
        "pure_noise",
        "pure_noise",
    ]
    assert "not a project-data trial" in report["notice"]
    assert f"Saved synthetic diagnostic to {output}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--timesteps", "0"], "must be positive"),
        (["--oos-segments", "0"], "must be positive"),
        (["--seeds", "1", "-1"], "seed must be between"),
    ],
)
def test_synthetic_check_rejects_invalid_arguments(
    trials: list[tuple],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    message: str,
):
    """Invalid options exit with a usage error before any trial runs.

    The cases are a non-positive budget, a non-positive number of
    out-of-sample segments and an out-of-range seed, with the message
    expected. Status 2 is argparse's usage-error code.
    """
    monkeypatch.setattr(sys, "argv", ["synthetic_learning_check", *arguments])

    with pytest.raises(SystemExit) as exit_info:
        synthetic_learning_check.main()

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert trials == []
