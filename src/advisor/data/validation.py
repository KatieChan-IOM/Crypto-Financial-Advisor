"""Validation for frozen daily OHLCV market data.

Every stage that takes market data (fetcher, snapshot writer and loader,
features, environment, baselines) runs ``validate_ohlcv`` first. Malformed
bars do not raise by themselves: a gap, duplicate, NaN or inverted candle
would flow quietly into returns, costs and rewards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The long format: one row per symbol per UTC day.
OHLCV_COLUMNS = (
    "timestamp",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
)
MARKET_SYMBOLS = ("BTC/USDT", "ETH/USDT")
PRICE_COLUMNS = ("open", "high", "low", "close")


def validate_ohlcv(data: pd.DataFrame) -> None:
    """Raise ``ValueError`` when daily BTC/ETH OHLCV data is invalid.

    ``data`` is a long frame with the ``OHLCV_COLUMNS`` columns. Extra
    columns and any row order are accepted and the frame is not modified.
    ``timestamp`` is the candle's open time: UTC-aware and at 00:00, so each
    bar is one UTC day. Exactly the ``MARKET_SYMBOLS`` must be present, each
    with one row per day and no gaps, and on identical dates. Prices must be
    positive and finite with ``low <= open, close <= high``; ``volume`` is in
    base-asset units and must be finite and non-negative.
    """
    missing_columns = set(OHLCV_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"OHLCV data is missing columns: {sorted(missing_columns)}"
        )
    if data.empty:
        raise ValueError("OHLCV data must not be empty")
    if data[list(OHLCV_COLUMNS)].isna().any().any():
        raise ValueError("OHLCV data must not contain missing values")
    # Compared by name: a frame in any other zone is refused rather than
    # converted, so local-time days cannot pass as UTC days.
    if (
        not isinstance(data["timestamp"].dtype, pd.DatetimeTZDtype)
        or str(data["timestamp"].dt.tz) != "UTC"
    ):
        raise ValueError("timestamps must use UTC")
    if not data["timestamp"].eq(data["timestamp"].dt.normalize()).all():
        raise ValueError("daily timestamps must be at UTC midnight")
    if set(data["symbol"].unique()) != set(MARKET_SYMBOLS):
        raise ValueError(f"symbols must be exactly {list(MARKET_SYMBOLS)}")
    if data.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("duplicate timestamps found for a symbol")

    numeric_columns = [*PRICE_COLUMNS, "volume"]
    if not all(
        pd.api.types.is_numeric_dtype(data[column])
        for column in numeric_columns
    ):
        raise ValueError("OHLCV fields must be numeric")
    if not np.isfinite(data[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must be finite")
    if (data[list(PRICE_COLUMNS)] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    # An impossible candle means bad data, and the Corwin-Schultz slippage
    # estimate is built from the high-low range.
    if not (data["high"] >= data[["open", "close"]].max(axis=1)).all():
        raise ValueError("high must be at least max(open, close)")
    if not (data["low"] <= data[["open", "close"]].min(axis=1)).all():
        raise ValueError("low must be at most min(open, close)")
    # Implied by the two checks above; kept so an edit to them cannot let an
    # inverted range through.
    if not (data["high"] >= data["low"]).all():
        raise ValueError("high must be at least low")
    if (data["volume"] < 0).any():
        raise ValueError("volume must be non-negative")

    # A missing day would stretch a return over two days and misplace the
    # next-open fill, and the environment steps both coins on one calendar.
    date_sets = []
    for symbol in MARKET_SYMBOLS:
        dates = pd.DatetimeIndex(
            data.loc[data["symbol"] == symbol, "timestamp"].sort_values()
        )
        # Defensive: the symbol-set check above already guarantees rows.
        if dates.empty:
            raise ValueError(f"no OHLCV data for {symbol}")
        expected = pd.date_range(dates[0], dates[-1], freq="D")
        if not dates.equals(expected):
            raise ValueError(f"missing daily bars for {symbol}")
        date_sets.append(dates)
    if not date_sets[0].equals(date_sets[1]):
        raise ValueError("BTC and ETH bars must be aligned on the same dates")
