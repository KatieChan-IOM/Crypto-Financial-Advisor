"""Market features: six per coin, twelve in total, from daily OHLCV bars.

Every feature at day t uses data up to day t's close only, so it is known
when an action is chosen at that close (the fill is at day t+1's open).
Features are unscaled here; :class:`advisor.features.FoldScaler` scales them
with each fold's training window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from advisor.config import WARMUP_DAYS
from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv

RETURN_WINDOWS = (1, 5, 20, 60)
# Shared by the volatility and the volume-baseline windows.
ROLLING_WINDOW = 20
FEATURE_NAMES = (
    *(f"ret_{n}d" for n in RETURN_WINDOWS),
    "vol_20d",
    "volume_change",
)


def _prefix(symbol: str) -> str:
    """Return the lower-case coin code of a pair, e.g. btc for BTC/USDT."""
    return symbol.split("/")[0].lower()


def feature_columns() -> list[str]:
    """Return the column order of :func:`compute_features`.

    Names are {coin}_{feature} (for example btc_ret_5d), all of the
    first coin's features followed by all of the second coin's.
    """
    return [
        f"{_prefix(symbol)}_{name}"
        for symbol in MARKET_SYMBOLS
        for name in FEATURE_NAMES
    ]


def compute_features(data: pd.DataFrame) -> pd.DataFrame:
    """Compute the 12 market features, indexed by UTC day.

    Each value at day t uses bars up to day t's close only:

    * ret_{1,5,20,60}d: log close-to-close return over that many days.
    * vol_20d: sample std (ddof 1) of the last 20 daily log returns,
      in daily units.
    * volume_change: log(volume_t / mean of the last 20 volumes,
      day t included).

    The first 60 days of each coin are dropped as warm-up (the longest
    look-back, which also covers the longest slippage window), so output
    starts at the 61st bar and is empty for 60 days or fewer.

    Raises:
        ValueError: If data is invalid OHLCV or a kept feature is not finite
            (a zero-volume bar makes volume_change infinite).
    """
    validate_ohlcv(data)
    columns: dict[str, pd.Series] = {}
    for symbol in MARKET_SYMBOLS:
        coin = data[data["symbol"] == symbol].set_index("timestamp")
        coin = coin.sort_index()
        log_close = coin["close"].transform(np.log)
        prefix = _prefix(symbol)
        for window in RETURN_WINDOWS:
            columns[f"{prefix}_ret_{window}d"] = log_close.diff(window)
        columns[f"{prefix}_vol_20d"] = (
            log_close.diff().rolling(ROLLING_WINDOW).std()
        )
        # A zero volume gives log(0) or 0/0. Silence the warnings only so the
        # non-finite guard below reports it once, with a clear message.
        with np.errstate(divide="ignore", invalid="ignore"):
            volume_ratio = (
                coin["volume"] / coin["volume"].rolling(ROLLING_WINDOW).mean()
            )
            columns[f"{prefix}_volume_change"] = volume_ratio.transform(np.log)

    features = pd.DataFrame(columns)[feature_columns()].iloc[WARMUP_DAYS:]
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError(
            "features must be finite after warm-up (zero-volume bars?)"
        )
    return features
