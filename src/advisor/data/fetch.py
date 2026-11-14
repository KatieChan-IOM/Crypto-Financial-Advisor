"""Fetching historical daily candles from Binance."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from time import sleep
from typing import Callable, Protocol, Sequence

import pandas as pd

from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv
from advisor.data.window import DataWindow

TIMEFRAME = "1d"
PAGE_LIMIT = 1000
MILLISECONDS_PER_DAY = 86_400_000
MAX_ATTEMPTS = 5
BACKOFF_SECONDS = 1.0


class OHLCVExchange(Protocol):
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int,
        limit: int,
        params: dict[str, int],
    ) -> Sequence[Sequence[float]]: ...


def _fetch_page_with_retry(
    exchange: OHLCVExchange,
    symbol: str,
    since: int,
    limit: int,
    params: dict[str, int],
    retry_on: tuple[type[BaseException], ...],
    pause: Callable[[float], None],
) -> Sequence[Sequence[float]]:
    """Fetch one page, retrying transient errors with exponential backoff."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return exchange.fetch_ohlcv(
                symbol, TIMEFRAME, since, limit, params
            )
        except retry_on:
            if attempt == MAX_ATTEMPTS:
                raise
            pause(BACKOFF_SECONDS * 2 ** (attempt - 1))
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
    start_ms = int(
        datetime.combine(start, time.min, tzinfo=timezone.utc).timestamp()
        * 1000
    )
    end_ms = int(
        datetime.combine(end, time.min, tzinfo=timezone.utc).timestamp() * 1000
    )
    cursor = start_ms
    candles: list[Sequence[float]] = []

    while cursor < end_ms:
        window.ensure_allowed(
            datetime.fromtimestamp(cursor / 1000, timezone.utc)
        )
        remaining_days = (end_ms - cursor + MILLISECONDS_PER_DAY - 1) // (
            MILLISECONDS_PER_DAY
        )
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
        eligible = [
            candle for candle in page if cursor <= int(candle[0]) < end_ms
        ]
        if not eligible:
            break
        candles.extend(eligible)
        next_cursor = int(eligible[-1][0]) + MILLISECONDS_PER_DAY
        if next_cursor <= cursor:
            raise RuntimeError(
                f"Binance pagination did not advance for {symbol}"
            )
        cursor = next_cursor

    if not candles:
        raise ValueError(f"Binance returned no daily candles for {symbol}")
    if min(int(candle[0]) for candle in candles) != start_ms:
        raise ValueError(
            f"Binance history for {symbol} does not start on "
            f"{start.isoformat()}"
        )
    expected_last_ms = end_ms - MILLISECONDS_PER_DAY
    if max(int(candle[0]) for candle in candles) != expected_last_ms:
        expected_last_date = (end - timedelta(days=1)).isoformat()
        raise ValueError(
            f"Binance history for {symbol} does not end on "
            f"{expected_last_date}"
        )
    return candles


def fetch_binance_ohlcv(
    start: date,
    end: date,
    window: DataWindow,
) -> pd.DataFrame:
    """Fetch BTC/ETH daily candles for ``[start, end)`` in UTC.

    The exclusive end lets callers use the configured test-start date without
    requesting any candle in the test block. ``volume`` is Binance's volume in
    the base asset (BTC or ETH), not in USDT. Transient ccxt network errors
    are retried with exponential backoff before the fetch fails.
    """
    if type(start) is not date or type(end) is not date:
        raise TypeError("fetch interval boundaries must be dates")
    if start >= end:
        raise ValueError("start must be earlier than end")
    window.ensure_allowed(start)
    window.ensure_allowed(end - timedelta(days=1))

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
    data = data.sort_values(["timestamp", "symbol"], ignore_index=True)
    validate_ohlcv(data)
    return data
