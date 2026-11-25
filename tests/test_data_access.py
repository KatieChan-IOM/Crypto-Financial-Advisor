"""Fetcher retry/backoff, the config-pinned loader and select_dates.

The retry tests drive _fetch_symbol with FlakyExchange, an offline
stand-in for the ccxt exchange. The snapshot and slicing tests read the
committed prototype snapshot through configs/proto.yaml, or build small
synthetic frames, so nothing here touches the network.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

import advisor.data.fetch as fetch_module
from advisor.config import load_config
from advisor.data import load_configured_snapshot, select_dates
from advisor.data.fetch import BACKOFF_SECONDS, _fetch_symbol
from advisor.data.window import DataWindow
from tests.helpers import daily_index, random_market

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "proto.yaml"
SNAPSHOTS = ROOT / "data" / "snapshots"


class FlakyExchange:
    """Offline stand-in for a ccxt exchange that fails a set number of times.

    It raises ConnectionError (standing in for ccxt.NetworkError) for
    the first failures requests, then serves candles. Unlike Binance it
    ignores params["until"] and has no page cap beyond limit.
    """

    def __init__(self, candles, failures: int) -> None:
        """Hold the candles to serve and how many requests must fail first."""
        self.candles = candles
        self.failures = failures
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
        """Count the request, then fail or return candles from since."""
        self.calls += 1
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionError("temporary network failure")
        return [c for c in self.candles if c[0] >= since][:limit]


def _candles(days: int = 3):
    """Daily candles from 2017-08-17 in ccxt's [ms, o, h, l, c, v] layout.

    The OHLC values are valid (low <= open, close <= high), and each
    candle opens at 00:00 UTC like a Binance daily bar.
    """
    return [
        [
            int(datetime(2017, 8, 17 + i, tzinfo=UTC).timestamp() * 1000),
            10,
            12,
            9,
            11,
            1,
        ]
        for i in range(days)
    ]


def _fetch(exchange, pauses, retry_on=(ConnectionError,)):
    """Fetch BTC/USDT for 17-19 August 2017 through _fetch_symbol.

    Backoff pauses are appended to pauses instead of sleeping, so retries
    take no real time and the schedule can be asserted. The guard's test
    start is the exclusive end date, as with the real configuration.
    """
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
    """Transient errors are retried, pausing 1x, 2x, 4x BACKOFF_SECONDS.

    Doubling pauses give a rate-limited or briefly unreachable API time to
    recover without hammering it.
    """
    # Three failures stay within the attempt limit, so the fourth call wins.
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
    """A persistent outage surfaces the original error after a bounded wait.

    The snapshot run must fail promptly, not hang or return empty data.
    """
    exchange = FlakyExchange(_candles(), failures=99)

    with pytest.raises(ConnectionError):
        _fetch(exchange, [])

    # The first try plus four retries.
    assert exchange.calls == 5


def test_errors_are_not_retried_unless_requested() -> None:
    """With no retry_on types the first error propagates after one call.

    Only errors known to be transient are retried; anything else (a bad
    request, say) must not be hidden behind backoff.
    """
    exchange = FlakyExchange(_candles(), failures=1)

    with pytest.raises(ConnectionError):
        _fetch(exchange, [], retry_on=())

    assert exchange.calls == 1


def test_a_zero_attempt_limit_fails_instead_of_returning_no_candles(
    monkeypatch,
) -> None:
    """An attempt limit below one fails loudly and never calls the exchange.

    Returning no candles would look like an exchange with no data.
    """
    # The retry loop reads MAX_ATTEMPTS at call time, so patching the
    # module attribute is enough.
    monkeypatch.setattr(fetch_module, "MAX_ATTEMPTS", 0)
    exchange = FlakyExchange(_candles(), failures=0)

    with pytest.raises(AssertionError, match="unreachable"):
        _fetch(exchange, [])

    assert exchange.calls == 0


def test_configured_snapshot_is_pinned_and_covers_the_prototype_window():
    """The config's pinned snapshot spans the window up to the test start.

    It must start on data_start and end the day before test_start,
    so the frozen file and the config agree and no test-block day is in it.
    """
    config = load_config(CONFIG)

    data = load_configured_snapshot(config, SNAPSHOTS)

    assert data["timestamp"].min().date() == config.window.data_start
    # test_start is exclusive, so the last bar is the day before.
    last_allowed = config.window.test_start - pd.Timedelta(days=1)
    assert data["timestamp"].max().date() == last_allowed


def test_select_dates_gives_explicit_half_open_slices() -> None:
    """Training and validation slices are half-open, disjoint and checked.

    An overlap would leak validation rows into training. Reversed bounds and
    a frame without timestamps are rejected.
    """
    config = load_config(CONFIG)
    data = load_configured_snapshot(config, SNAPSHOTS)

    train = select_dates(
        data, config.window.train_start, config.window.train_end
    )
    validation = select_dates(
        data, config.window.validation_start, config.window.validation_end
    )

    # Literal dates from docs/methods.md, so a silent change to the fold
    # boundaries in the config is noticed here.
    assert train["timestamp"].max().date() == date(2019, 5, 16)
    assert validation["timestamp"].min().date() == date(2019, 5, 17)
    assert not set(train["timestamp"]) & set(validation["timestamp"])
    with pytest.raises(ValueError, match="earlier"):
        select_dates(data, date(2019, 1, 2), date(2019, 1, 1))
    with pytest.raises(ValueError, match="timestamp column"):
        select_dates(
            pd.DataFrame({"a": [1]}), date(2019, 1, 1), date(2019, 1, 2)
        )


def test_select_dates_slices_ohlcv_rows_and_keeps_index_labels() -> None:
    """OHLCV rows for [start, end) are kept for both coins, labels intact.

    Original index labels let callers line a slice up with its source frame.
    """
    market = random_market(6, start="2019-01-01")

    selected = select_dates(market, date(2019, 1, 2), date(2019, 1, 4))

    assert selected["timestamp"].dt.strftime("%m-%d").tolist() == [
        "01-02",
        "01-03",
        "01-02",
        "01-03",
    ]
    assert selected["symbol"].tolist() == ["BTC/USDT"] * 2 + ["ETH/USDT"] * 2
    # BTC occupies labels 0-5 and ETH 6-11, so the 2nd and 3rd are 1, 2, 7, 8.
    assert selected.index.tolist() == [1, 2, 7, 8]


def test_select_dates_slices_feature_frames_by_utc_date() -> None:
    """Feature frames are cut by UTC date whatever zone their index uses.

    Local midnight must not shift a day across a fold boundary.
    """
    index = daily_index(4, "2019-01-01")
    features = pd.DataFrame({"x": range(4)}, index=index)
    # 08:00 in Shanghai is 00:00 UTC, so local time must not shift the days.
    shanghai = features.set_axis(index.tz_convert("Asia/Shanghai"))

    for frame in (features, shanghai):
        selected = select_dates(frame, date(2019, 1, 2), date(2019, 1, 4))
        assert selected["x"].tolist() == [1, 2]


def test_select_dates_refuses_naive_timestamps() -> None:
    """Timezone-naive timestamps raise TypeError.

    Without a zone the UTC day boundary would be a guess.
    """
    naive = pd.DataFrame(
        {"x": range(3)}, index=pd.date_range("2019-01-01", periods=3)
    )

    # No match: the error is pandas' own, from comparing naive timestamps
    # with UTC-aware bounds.
    with pytest.raises(TypeError):
        select_dates(naive, date(2019, 1, 1), date(2019, 1, 3))


@pytest.mark.parametrize(
    ("start", "end", "error", "message"),
    [
        (datetime(2019, 1, 1), date(2019, 1, 2), TypeError, "dates"),
        (date(2019, 1, 1), "2019-01-02", TypeError, "dates"),
        (date(2019, 1, 2), date(2019, 1, 2), ValueError, "earlier"),
    ],
)
def test_select_dates_rejects_bad_boundaries(
    start, end, error, message
) -> None:
    """Boundaries must be plain dates in strict order.

    The parameter axis is the defect: a datetime start, a string end and an
    empty interval. Bounds are whole UTC days, and an empty or reversed
    interval would otherwise return no rows without complaint.
    """
    features = pd.DataFrame(
        {"x": range(3)}, index=daily_index(3, "2019-01-01")
    )

    with pytest.raises(error, match=message):
        select_dates(features, start, end)
