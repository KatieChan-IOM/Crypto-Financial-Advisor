"""Tests for the environment sanity run and the synthetic learning check.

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

from advisor.analysis import ppo_crosscheck, synthetic_check
from advisor.analysis.env_sanity import (
    ACTION_NAMES,
    check_buy_and_hold,
    plot_equity_curves,
    run_sanity,
)
from advisor.config import ExperimentConfig, load_config
from advisor.synthetic import make_market
from scripts import synthetic_learning_check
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


def test_constant_btc_must_equal_buy_and_hold_after_the_entry_cost():
    """Constant-BTC equity equal to buy-and-hold, net of entry cost, passes.

    A position that never trades again pays only its entry fee and slippage,
    so the sanity run can compare it exactly with buy-and-hold.
    """
    market, decision_days = _btc_market()
    # Filled at the open of day 2 (102), marked at the close of day 4 (107).
    expected = 107.0 / 102.0 * (1 - 0.001)

    assert check_buy_and_hold(
        expected, market, decision_days, 0.001
    ) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "final_equity",
    [
        107.0 / 102.0 * (1 - 0.001) * (1 + 1e-6),
        # Ignoring the entry cost is also a mismatch.
        107.0 / 102.0,
    ],
)
def test_a_constant_btc_mismatch_fails_the_sanity_check(final_equity: float):
    """A constant-BTC curve that differs from buy-and-hold is rejected.

    The cases are final equities to reject: one off by a relative 1e-6, far
    above the check's tolerance, and one that ignores the entry cost.
    """
    market, decision_days = _btc_market()

    with pytest.raises(ValueError, match="does not match buy-and-hold"):
        check_buy_and_hold(final_equity, market, decision_days, 0.001)


def test_sanity_run_on_a_synthetic_market_passes_its_own_check(
    tmp_path: Path,
):
    """The whole sanity run holds its invariant on a synthetic market.

    Every policy gets one curve over the full training window, 100% BTC
    matches buy-and-hold, and the plot is written.
    """
    config = load_config(CONFIG_PATH)
    run = run_sanity(config, make_market(700, seed=1, signal=0.0))

    assert list(run.curves) == [*ACTION_NAMES, "Random"]
    assert {len(curve) for curve in run.curves.values()} == {
        len(run.decision_days)
    }
    check_buy_and_hold(
        run.curves["100% BTC"][-1],
        run.market,
        run.decision_days,
        run.btc_entry_cost,
    )
    output = tmp_path / "plots" / "sanity.png"
    plot_equity_curves(run.curves, output)
    assert output.stat().st_size > 0


@pytest.fixture
def trials(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Replace the slow trial with a recorder of its arguments.

    run_trial trains SB3 on a synthetic market; this stand-in only notes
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

    # Patched where run_synthetic_check looks run_trial up.
    monkeypatch.setattr(synthetic_check, "run_trial", record)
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


def test_synthetic_trial_trains_and_scores_every_segment() -> None:
    """One real trial, shrunk to a single rollout, scores each segment.

    The trained steps are the requested budget rounded up to whole rollouts,
    and the median skips nothing because every segment's Sharpe is defined.
    """
    config = _tiny_config()

    result = synthetic_check.run_trial(
        config, "planted_signal", 0.3, seed=1, timesteps=8, oos_segments=2
    )

    assert result["scenario"] == "planted_signal"
    assert result["trained_timesteps"] == 8
    assert len(result["out_of_sample"]) == 2
    assert set(result["in_sample"]) == {
        "annualized_return",
        "sharpe",
        "max_drawdown",
        "turnover",
        "total_costs",
    }


def test_crosscheck_pair_reproduces_sb3_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a one-rollout budget the scratch PPO's scores equal SB3's.

    The scratch PPO is built to reproduce SB3, so identical data and seed
    give identical results; the report's implementation_matches_sb3 relies
    on this.
    """
    monkeypatch.setattr(ppo_crosscheck, "TIMESTEPS", 8)
    monkeypatch.setattr(ppo_crosscheck, "OOS_SEGMENTS", 1)
    config = _tiny_config()

    run = ppo_crosscheck.run_pair(config, "planted_signal", 0.3, seed=1)

    assert run["sb3"]["trained_timesteps"] == 8
    assert ppo_crosscheck.matches_sb3([run])
    assert ppo_crosscheck.trained_timesteps(config) == 8


def _tiny_config() -> ExperimentConfig:
    """The proto config shrunk to one eight-step rollout (4 envs x 2)."""
    config = load_config(CONFIG_PATH)
    return replace(
        config,
        ppo=replace(config.ppo, n_steps=2, batch_size=4, n_epochs=1),
    )
