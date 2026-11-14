"""Retry/backoff in the fetcher and the config-pinned snapshot loader."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from advisor.config import load_config
from advisor.data import load_configured_snapshot, select_dates
from advisor.data.fetch import BACKOFF_SECONDS, _fetch_symbol
from advisor.data.window import DataWindow

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "proto.yaml"
SNAPSHOTS = ROOT / "data" / "snapshots"


class FlakyExchange:
    def __init__(self, candles, failures: int) -> None:
        self.candles = candles
        self.failures = failures
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
        self.calls += 1
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionError("temporary network failure")
        return [c for c in self.candles if c[0] >= since][:limit]


def _candles(days: int = 3):
    return [
        [
            int(
                datetime(2017, 8, 17 + i, tzinfo=timezone.utc).timestamp()
                * 1000
            ),
            10,
            12,
            9,
            11,
            1,
        ]
        for i in range(days)
    ]


def _fetch(exchange, pauses, retry_on=(ConnectionError,)):
    return _fetch_symbol(
        exchange,
        "BTC/USDT",
        date(2017, 8, 17),
        date(2017, 8, 20),
        DataWindow("prototype", date(2017, 8, 20)),
        retry_on=retry_on,
        pause=pauses.append,
    )


def test_transient_errors_are_retried_with_exponential_backoff() -> None:
    exchange = FlakyExchange(_candles(), failures=3)
    pauses: list[float] = []

    result = _fetch(exchange, pauses)

    assert len(result) == 3
    assert pauses == [
        BACKOFF_SECONDS,
        2 * BACKOFF_SECONDS,
        4 * BACKOFF_SECONDS,
    ]


def test_persistent_errors_are_raised_after_the_attempt_limit() -> None:
    exchange = FlakyExchange(_candles(), failures=99)

    with pytest.raises(ConnectionError):
        _fetch(exchange, [])

    assert exchange.calls == 5


def test_errors_are_not_retried_unless_requested() -> None:
    exchange = FlakyExchange(_candles(), failures=1)

    with pytest.raises(ConnectionError):
        _fetch(exchange, [], retry_on=())

    assert exchange.calls == 1


def test_configured_snapshot_is_pinned_and_covers_the_prototype_window():
    config = load_config(CONFIG)

    data = load_configured_snapshot(config, SNAPSHOTS)

    assert data["timestamp"].min().date() == config.window.data_start
    last_allowed = config.window.test_start - pd.Timedelta(days=1)
    assert data["timestamp"].max().date() == last_allowed


def test_select_dates_gives_explicit_half_open_slices() -> None:
    config = load_config(CONFIG)
    data = load_configured_snapshot(config, SNAPSHOTS)

    train = select_dates(
        data, config.window.train_start, config.window.train_end
    )
    validation = select_dates(
        data, config.window.validation_start, config.window.validation_end
    )

    assert train["timestamp"].max().date() == date(2019, 5, 16)
    assert validation["timestamp"].min().date() == date(2019, 5, 17)
    assert not set(train["timestamp"]) & set(validation["timestamp"])
    with pytest.raises(ValueError, match="earlier"):
        select_dates(data, date(2019, 1, 2), date(2019, 1, 1))
    with pytest.raises(ValueError, match="timestamp column"):
        select_dates(
            pd.DataFrame({"a": [1]}), date(2019, 1, 1), date(2019, 1, 2)
        )
