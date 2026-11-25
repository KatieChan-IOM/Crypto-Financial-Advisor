"""Synthetic BTC/ETH market builders shared by the tests.

Every builder returns small, deterministic data in the shape the real
pipeline uses: long OHLCV frames with UTC-midnight daily timestamps, or a
feature frame indexed by those days. Tests build their markets here rather
than loading the frozen snapshot, so they run offline, are fast, and have
prices simple enough to work out by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from advisor.data.validation import MARKET_SYMBOLS
from advisor.features.engineering import feature_columns

# The two traded markets in the order every block and column uses: BTC, ETH.
SYMBOLS = MARKET_SYMBOLS
# The first training day of configs/proto.yaml, so date-based tests mirror
# the project's real windows.
START = "2017-10-16"


def daily_index(days: int, start: str = START) -> pd.DatetimeIndex:
    """Return days consecutive UTC-midnight days beginning at start.

    This is the index and timestamp convention of the real data (UTC,
    midnight, no gaps), which the data validators and the environment insist
    on.
    """
    return pd.date_range(start, periods=days, freq="D", tz="UTC")


def ohlc(open_, close, widen=0.01) -> dict[str, np.ndarray]:
    """Build bars whose high and low sit widen outside open and close.

    open_ and close are equal-length sequences. widen is a
    fraction (0.01 is 1%) and may be one number or an array with one value
    per bar. High is max(open, close) * (1 + widen) and low is
    min(open, close) * (1 - widen), so every bar is valid by
    construction (low <= open, close <= high) and has a known range.
    Returns a dict with open, high, low and close float
    arrays; pass it to market_frame.
    """
    open_ = np.asarray(open_, dtype=float)
    close = np.asarray(close, dtype=float)
    return {
        "open": open_,
        "high": np.maximum(open_, close) * (1 + widen),
        "low": np.minimum(open_, close) * (1 - widen),
        "close": close,
    }


def market_frame(timestamps, btc, eth, volume=100.0) -> pd.DataFrame:
    """Build a long OHLCV frame with one block per coin, BTC then ETH.

    btc and eth are bar dicts as returned by ohlc, each with one
    value per timestamp. The frame has the columns timestamp, symbol,
    open, high, low, close and volume and passes
    validate_ohlcv when the bars are valid. volume is one shared
    value or array; a volume entry in a bar dict overrides it for that
    coin.
    """
    frames = []
    for symbol, bars in zip(SYMBOLS, (btc, eth), strict=True):
        columns = {"timestamp": timestamps, "symbol": symbol, **bars}
        columns.setdefault("volume", volume)
        frames.append(pd.DataFrame(columns))
    return pd.concat(frames, ignore_index=True)


def zero_features(timestamps) -> pd.DataFrame:
    """Return all-zero scaled features indexed by timestamps.

    Zero is the training mean of a scaled feature, so the observation then
    carries only the portfolio weights. Use it when a test is about
    execution, costs, rewards or episode mechanics and the features
    themselves should not matter. The columns are feature_columns().
    """
    return pd.DataFrame(
        np.zeros((len(timestamps), len(feature_columns()))),
        index=timestamps,
        columns=feature_columns(),
    )


def random_market(days: int, seed: int = 0, start: str = START):
    """Build a two-coin random-walk market with random ranges and volumes.

    Each coin's daily log returns are Gaussian with a 3% standard deviation
    and its price starts at 100. Every open equals the previous close (no
    overnight gaps), so only the first open is the starting 100. High-low
    ranges are random, 0.2% to 3% outside open and close, and volumes
    uniform from 100 to 200, so features and slippage are well defined. The
    same seed always gives the same market. Returns a frame from
    market_frame.
    """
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
