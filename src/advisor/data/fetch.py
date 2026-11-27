"""Fetching historical daily BTC/ETH candles from Binance.

This is the only module that talks to the live exchange. It runs once, from
scripts/fetch_snapshot.py, to create a snapshot; experiments never call
it and read the frozen, hash-verified Parquet files instead. Everything is
UTC: a daily candle is stamped with its open time, 00:00 UTC.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from time import sleep
from typing import Protocol

import pandas as pd

from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv
from advisor.data.window import DataWindow

TIMEFRAME = "1d"
PAGE_LIMIT = 1000  # most candles Binance returns per request
MILLISECONDS_PER_DAY = 86_400_000
MAX_ATTEMPTS = 5  # tries per page, including the first
BACKOFF_SECONDS = 1.0  # pause before the first retry; doubles each time


class OHLCVExchange(Protocol):
    """The part of a ccxt exchange that the fetcher uses.

    A protocol, so tests can supply an offline fake. since is the open
    time of the first candle wanted and params["until"] the open time of
    the last one to include, both in Unix milliseconds. Each candle is
    [open_time_ms, open, high, low, close, volume].
    """

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int,
        limit: int,
        params: dict[str, int],
    ) -> Sequence[Sequence[float]]:
        """Return up to limit daily candles opening at or after since.

        Candles are in ascending time order. A real exchange may return
        fewer than limit candles or ignore params["until"], which is
        why the fetcher filters and re-checks every page itself.
        """
        ...


def _fetch_page_with_retry(
    exchange: OHLCVExchange,
    symbol: str,
    since: int,
    limit: int,
    params: dict[str, int],
    retry_on: tuple[type[BaseException], ...],
    pause: Callable[[float], None],
) -> Sequence[Sequence[float]]:
    """Fetch one page, retrying transient errors with exponential backoff.

    Only exceptions in retry_on are retried, after pauses of
    BACKOFF_SECONDS doubling each time (1, 2, 4 and 8 seconds by
    default); anything else propagates at once. The last error is re-raised
    once MAX_ATTEMPTS tries have failed.
    """
    # Backing off gives a rate-limited or briefly unreachable API time to
    # recover. The total wait stays under half a minute, so a real outage
    # still fails promptly instead of hanging the snapshot run.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return exchange.fetch_ohlcv(
                symbol, TIMEFRAME, since, limit, params
            )
        except retry_on:
            if attempt == MAX_ATTEMPTS:
                raise
            pause(BACKOFF_SECONDS * 2 ** (attempt - 1))
    # Only reachable with MAX_ATTEMPTS < 1; fail loudly rather than return
    # no candles as if the exchange had none.
    raise AssertionError("unreachable")


def _fetch_symbol(
    exchange: OHLCVExchange,
    symbol: str,
    start: date,
    end: date,
    window: DataWindow,
    retry_on: tuple[type[BaseException], ...] = (),
    pause: Callable[[float], None] = sleep,
) -> list[Sequence[float]]:
    """Fetch every daily candle of one symbol for [start, end) in UTC.

    Pages forward from start, keeping only candles inside the interval.
    Gaps in between are left to validate_ohlcv.

    Args:
        retry_on: Transient exception types to retry.
        pause: Replaces time.sleep, so tests need not wait.

    Returns:
        Raw [open_time_ms, open, high, low, close, volume] rows from start
        to the day before end.

    Raises:
        ValueError: If a page starts in the test block, or the history does
            not run from start to the day before end.
        RuntimeError: If pagination stops advancing.
    """
    start_ms = _utc_midnight_ms(start)
    end_ms = _utc_midnight_ms(end)
    cursor = start_ms
    candles: list[Sequence[float]] = []

    while cursor < end_ms:
        # Only the page start is checked here: a page can span many days, so
        # the caller must already have checked the last day of the interval.
        window.ensure_allowed(datetime.fromtimestamp(cursor / 1000, UTC))
        remaining_days = (end_ms - cursor + MILLISECONDS_PER_DAY - 1) // (
            MILLISECONDS_PER_DAY
        )
        # Binance's end time is inclusive, so end_ms - 1 keeps the
        # exclusive end day out of the request.
        page = _fetch_page_with_retry(
            exchange,
            symbol,
            cursor,
            min(PAGE_LIMIT, remaining_days),
            {"until": end_ms - 1},
            retry_on,
            pause,
        )
        if not page:
            break
        # Do not rely on the exchange honouring since and until: a
        # stray candle on or after end must never be kept.
        eligible = [
            candle for candle in page if cursor <= int(candle[0]) < end_ms
        ]
        if not eligible:
            break
        candles.extend(eligible)
        # Resume after the last candle received, not after a full page,
        # because Binance may return fewer rows than requested.
        next_cursor = int(eligible[-1][0]) + MILLISECONDS_PER_DAY
        # Unreachable while eligible only holds candles at or after the
        # cursor; it stops a future change to that filter looping forever.
        if next_cursor <= cursor:
            raise RuntimeError(
                f"Binance pagination did not advance for {symbol}"
            )
        cursor = next_cursor

    _check_coverage(candles, symbol, start, end)
    return candles


def _utc_midnight_ms(day: date) -> int:
    """Return the UTC midnight that starts day, in epoch milliseconds."""
    return int(datetime.combine(day, time.min, tzinfo=UTC).timestamp() * 1000)


def _check_coverage(
    candles: list[Sequence[float]], symbol: str, start: date, end: date
) -> None:
    """Raise ValueError unless candles run from start to the day before end.

    Without this a coin listed after start, or data that stops early,
    would give a short but self-consistent frame and silently shrink the
    research window.
    """
    if not candles:
        raise ValueError(f"Binance returned no daily candles for {symbol}")
    open_times = [int(candle[0]) for candle in candles]
    if min(open_times) != _utc_midnight_ms(start):
        raise ValueError(
            f"Binance history for {symbol} does not start on "
            f"{start.isoformat()}"
        )
    if max(open_times) != _utc_midnight_ms(end) - MILLISECONDS_PER_DAY:
        expected_last_date = (end - timedelta(days=1)).isoformat()
        raise ValueError(
            f"Binance history for {symbol} does not end on "
            f"{expected_last_date}"
        )


def fetch_binance_ohlcv(
    start: date,
    end: date,
    window: DataWindow,
) -> pd.DataFrame:
    """Fetch BTC/ETH daily candles for [start, end) in UTC.

    The exclusive end lets callers pass the test-start date without
    requesting any test candle. Binance stamps candles with their open time
    and today's is unfinished, so end should not be after today (UTC).
    Transient ccxt network errors are retried with exponential backoff.

    Returns:
        A long frame with OHLCV_COLUMNS (volume in the base coin, not USDT),
        sorted by timestamp then symbol and checked by validate_ohlcv.

    Raises:
        TypeError: If start or end is not an exact date.
        ValueError: If start >= end, the guard refuses the interval, or a
            coin's history is missing or incomplete.
    """
    if type(start) is not date or type(end) is not date:
        raise TypeError("fetch interval boundaries must be dates")
    if start >= end:
        raise ValueError("start must be earlier than end")
    # Check both ends before any network request, so a refused interval never
    # reaches the exchange.
    window.ensure_allowed(start)
    window.ensure_allowed(end - timedelta(days=1))

    # ccxt is slow to import and only a live fetch needs it, so keep it off
    # the import path of the offline experiment code and the tests.
    import ccxt

    exchange = ccxt.binance({"enableRateLimit": True})
    exchange.load_markets()
    result: list[dict[str, object]] = []
    for symbol in MARKET_SYMBOLS:
        if symbol not in exchange.markets:
            raise ValueError(f"{symbol} is not available on Binance")
        for candle in _fetch_symbol(
            exchange,
            symbol,
            start,
            end,
            window,
            retry_on=(ccxt.NetworkError,),
        ):
            timestamp, open_, high, low, close, volume = candle
            result.append(
                {
                    "timestamp": pd.Timestamp(timestamp, unit="ms", tz="UTC"),
                    "symbol": symbol,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                }
            )

    data = pd.DataFrame(result)
    # A fixed row order, independent of the symbol loop, keeps the snapshot
    # content stable for identical data.
    data = data.sort_values(["timestamp", "symbol"], ignore_index=True)
    validate_ohlcv(data)
    return data
