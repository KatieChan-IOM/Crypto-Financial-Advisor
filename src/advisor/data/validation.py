"""Validation for frozen daily OHLCV market data."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
    """Raise ``ValueError`` when daily BTC/ETH OHLCV data is invalid."""
    missing_columns = set(OHLCV_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"OHLCV data is missing columns: {sorted(missing_columns)}"
        )
    if data.empty:
        raise ValueError("OHLCV data must not be empty")
    if data[list(OHLCV_COLUMNS)].isna().any().any():
        raise ValueError("OHLCV data must not contain missing values")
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
    if not (data["high"] >= data[["open", "close"]].max(axis=1)).all():
        raise ValueError("high must be at least max(open, close)")
    if not (data["low"] <= data[["open", "close"]].min(axis=1)).all():
        raise ValueError("low must be at most min(open, close)")
    if not (data["high"] >= data["low"]).all():
        raise ValueError("high must be at least low")
    if (data["volume"] < 0).any():
        raise ValueError("volume must be non-negative")

    date_sets = []
    for symbol in MARKET_SYMBOLS:
        dates = pd.DatetimeIndex(
            data.loc[data["symbol"] == symbol, "timestamp"].sort_values()
        )
        if dates.empty:
            raise ValueError(f"no OHLCV data for {symbol}")
        expected = pd.date_range(dates[0], dates[-1], freq="D")
        if not dates.equals(expected):
            raise ValueError(f"missing daily bars for {symbol}")
        date_sets.append(dates)
    if not date_sets[0].equals(date_sets[1]):
        raise ValueError("BTC and ETH bars must be aligned on the same dates")
