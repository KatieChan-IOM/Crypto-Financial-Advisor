"""Synthetic BTC/ETH market builders shared by the tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from advisor.data.validation import MARKET_SYMBOLS
from advisor.features.engineering import feature_columns

SYMBOLS = MARKET_SYMBOLS
START = "2017-10-16"


def daily_index(days: int, start: str = START) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=days, freq="D", tz="UTC")


def ohlc(open_, close, widen=0.01) -> dict[str, np.ndarray]:
    """Bars whose high and low sit ``widen`` outside open and close."""
    open_ = np.asarray(open_, dtype=float)
    close = np.asarray(close, dtype=float)
    return {
        "open": open_,
        "high": np.maximum(open_, close) * (1 + widen),
        "low": np.minimum(open_, close) * (1 - widen),
        "close": close,
    }


def market_frame(timestamps, btc, eth, volume=100.0) -> pd.DataFrame:
    """Long OHLCV frame with one block per coin, from per-coin bar dicts.

    A ``volume`` entry in a bar dict overrides the shared ``volume``.
    """
    frames = []
    for symbol, bars in zip(SYMBOLS, (btc, eth), strict=True):
        columns = {"timestamp": timestamps, "symbol": symbol, **bars}
        columns.setdefault("volume", volume)
        frames.append(pd.DataFrame(columns))
    return pd.concat(frames, ignore_index=True)


def zero_features(timestamps) -> pd.DataFrame:
    return pd.DataFrame(
        np.zeros((len(timestamps), len(feature_columns()))),
        index=timestamps,
        columns=feature_columns(),
    )


def random_market(days: int, seed: int = 0, start: str = START):
    """Two-coin random walk with random high-low ranges and volumes."""
    rng = np.random.default_rng(seed)
    # Volume has its own stream so the price paths stay fixed per seed.
    volume_rng = np.random.default_rng([seed, 1])
    bars = []
    for _ in SYMBOLS:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, days)))
        open_ = np.concatenate(([100.0], close[:-1]))
        bars.append(
            {
                **ohlc(open_, close, rng.uniform(0.002, 0.03, days)),
                "volume": volume_rng.uniform(100, 200, days),
            }
        )
    return market_frame(daily_index(days, start), *bars)
