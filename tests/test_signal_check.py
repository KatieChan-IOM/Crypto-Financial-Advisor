"""Tests for the training-window signal check."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advisor.analysis import (
    check_signals,
    format_signal_check,
    run_signal_check,
)
from advisor.analysis.signal_check import _momentum_targets
from advisor.config import WindowConfig, load_config
from scripts import signal_check as signal_check_script
from tests.helpers import daily_index, market_frame, ohlc

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "proto.yaml"
FIRST_DAY = "2020-01-01"
DAYS = 300
# 60 days after 2020-01-01 (a leap year) is 1 March.
WINDOW = WindowConfig(
    data_start=date(2020, 1, 1),
    train_start=date(2020, 3, 1),
    train_end=date(2020, 9, 1),
    validation_start=date(2020, 9, 1),
    validation_end=date(2020, 10, 1),
    test_start=date(2020, 10, 1),
)


def _config(**overrides):
    """Return the proto config on the synthetic window, without slippage.

    overrides replace any config field, including slippage_model.
    """
    settings = {"window": WINDOW, "slippage_model": "none", **overrides}
    return replace(load_config(CONFIG_PATH), **settings)


def _market(persistence: float, seed: int = 0) -> pd.DataFrame:
    """Build a two-coin market whose daily returns have a given persistence.

    Each coin's log return is persistence times yesterday's plus noise, so a
    positive value plants a next-day signal in the one-day-return feature
    and zero gives independent returns. Volumes are random (a constant
    volume would make its feature constant) and each open is the previous
    close.
    """
    rng = np.random.default_rng(seed)
    bars = []
    for _ in range(2):
        returns = np.zeros(DAYS)
        noise = rng.normal(0, 0.03, DAYS)
        for step in range(1, DAYS):
            returns[step] = persistence * returns[step - 1] + noise[step]
        close = 100 * np.exp(np.cumsum(returns))
        open_ = np.concatenate(([100.0], close[:-1]))
        bars.append(
            {
                **ohlc(open_, close, rng.uniform(0.002, 0.02, DAYS)),
                "volume": rng.uniform(100, 200, DAYS),
            }
        )
    return market_frame(daily_index(DAYS, FIRST_DAY), *bars)


def test_a_planted_next_day_signal_is_found_and_noise_is_not():
    """Persistent returns give the one-day return a significant IC.

    With persistence 0.4 the previous day's return predicts the next, so both
    coins' one-day-return features should pass the Holm correction. With
    independent returns no feature does: the 12 tests are a family, and Holm
    keeps the chance of any false positive near 5%.
    """
    signal = check_signals(_market(0.4), _config())
    noise = check_signals(_market(0.0), _config())

    significant = {
        item.feature for item in signal.feature_signals if item.p_holm < 0.05
    }
    assert {"btc_ret_1d", "eth_ret_1d"} <= significant
    assert all(
        item.ic > 0.15
        for item in signal.feature_signals
        if item.feature in {"btc_ret_1d", "eth_ret_1d"}
    )
    assert not [item for item in noise.feature_signals if item.p_holm < 0.05]


def test_the_check_reports_every_measurement_for_the_training_window():
    """The report covers both coins' lags, all 12 features and six rules.

    The window ends on the last training day (1 September is validation),
    one return is lost to the lookahead of the final day, and the BTC/ETH
    correlation of independent returns is small.
    """
    check = check_signals(_market(0.0), _config())

    assert (check.window_start, check.window_end) == (
        "2020-03-01",
        "2020-08-31",
    )
    training_days = (date(2020, 9, 1) - date(2020, 3, 1)).days
    assert check.n_returns == training_days - 1
    assert len(check.autocorrelations) == 10
    assert {row.coin for row in check.autocorrelations} == {"btc", "eth"}
    assert [signal.feature for signal in check.feature_signals][:2] == [
        "btc_ret_1d",
        "btc_ret_5d",
    ]
    assert len(check.feature_signals) == 12
    assert [item.strategy for item in check.references] == [
        "momentum_60d",
        "momentum_60d_no_costs",
        "buy_and_hold_btc",
        "buy_and_hold_eth",
        "equal_weight_btc_eth",
        "cash",
    ]
    assert abs(check.return_correlation) < 0.2
    cash = check.references[-1]
    assert (cash.cumulative_return, cash.sharpe, cash.turnover) == (
        0.0,
        None,
        0.0,
    )


def test_costs_reduce_the_momentum_rule_and_free_trading_matches_its_gross():
    """With fees and slippage the rule earns less than without them.

    The no-cost variant pays nothing and its trades are identical, so the
    gap between the two is exactly the costs.
    """
    check = check_signals(
        _market(0.0),
        _config(fee_rate=0.002, slippage_model="fixed_bps", slippage_bps=10.0),
    )
    net, gross = check.references[:2]

    assert gross.total_costs == 0.0
    assert net.turnover == pytest.approx(gross.turnover)
    assert net.total_costs > 0
    assert net.cumulative_return < gross.cumulative_return


def test_nothing_after_the_training_window_changes_the_report():
    """Rewriting every later day leaves the report identical.

    The check must use training days only: validation and test prices are
    scaled by 50 here, and a statistic that touched them would move.
    """
    market = _market(0.2)
    later = market["timestamp"] >= pd.Timestamp("2020-09-01", tz="UTC")
    altered = market.copy()
    for column in ("open", "high", "low", "close"):
        altered.loc[later, column] *= 50
    altered.loc[later, "volume"] *= 1000

    assert check_signals(altered, _config()) == check_signals(
        market, _config()
    )


@pytest.mark.parametrize(
    ("ret_60d", "expected"),
    [
        ((0.1, -0.1), [1.0, 0.0]),
        ((-0.1, 0.1), [0.0, 1.0]),
        ((0.1, 0.1), [0.5, 0.5]),
        ((-0.1, -0.2), [0.0, 0.0]),
        ((0.0, 0.0), [0.0, 0.0]),
    ],
)
def test_momentum_is_long_each_coin_with_a_positive_60_day_return(
    ret_60d, expected
):
    """Long the coins whose 60-day return is positive, split equally.

    Cash when neither is positive (zero is not positive). The final decision
    day has no next-day step, so its row is dropped.
    """
    features = pd.DataFrame(
        {
            "btc_ret_60d": [ret_60d[0], 9.0],
            "eth_ret_60d": [ret_60d[1], 9.0],
        }
    )

    np.testing.assert_array_equal(_momentum_targets(features), [expected])


def test_the_report_names_what_it_measured_and_flags_significance():
    """The text report has each section and stars a significant feature."""
    check = check_signals(_market(0.4), _config())

    text = format_signal_check(check)

    assert "Signal check on the training window only (2020-03-01 to" in text
    assert "Exploratory; not a result." in text
    assert "Autocorrelation of daily log returns" in text
    assert "Fixed rules on the training days" in text
    star_lines = [
        line for line in text.splitlines() if line.startswith("  btc_ret_1d")
    ]
    assert star_lines
    assert star_lines[0].endswith(" *")
    assert "momentum_60d_no_costs" in text
    assert "cash" in text and "Sharpe n/a" in text


def test_the_committed_snapshot_gives_the_documented_training_window():
    """On the frozen snapshot the check covers 577 training returns.

    The loader checks the snapshot against the manifest, so this is also a
    guard that the check reads only the pinned file and never the test block.
    """
    check = run_signal_check(
        load_config(CONFIG_PATH), ROOT / "data" / "snapshots"
    )

    assert (check.window_start, check.window_end) == (
        "2017-10-16",
        "2019-05-16",
    )
    assert check.n_returns == 577
    assert len(check.feature_signals) == 12


def test_the_script_prints_the_report_and_writes_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """The command prints the report and saves it as strict JSON."""
    output = tmp_path / "out" / "signal_check.json"

    signal_check_script.main(
        ["--config", str(CONFIG_PATH), "--output", str(output)]
    )

    printed = capsys.readouterr().out
    assert "Signal check on the training window only" in printed
    assert f"Report written: {output}" in printed
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["n_returns"] == 577
    assert {"autocorrelations", "feature_signals", "references"} <= set(saved)
    assert saved == json.loads(
        json.dumps(
            asdict(
                run_signal_check(
                    load_config(CONFIG_PATH), ROOT / "data" / "snapshots"
                )
            )
        )
    )
