"""Market features: six per coin, twelve in total, from daily OHLCV bars."""

from __future__ import annotations

import numpy as np
import pandas as pd

from advisor.config import WARMUP_DAYS
from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv

RETURN_WINDOWS = (1, 5, 20, 60)
ROLLING_WINDOW = 20
FEATURE_NAMES = (
    *(f"ret_{n}d" for n in RETURN_WINDOWS),
    "vol_20d",
    "volume_change",
)


def _prefix(symbol: str) -> str:
    return symbol.split("/")[0].lower()


def feature_columns() -> list[str]:
    """Column order of :func:`compute_features`."""
    return [
        f"{_prefix(symbol)}_{name}"
        for symbol in MARKET_SYMBOLS
        for name in FEATURE_NAMES
    ]


def compute_features(data: pd.DataFrame) -> pd.DataFrame:
    """Compute the 12 market features, indexed by UTC day.

    Every value at day t uses bars up to and including day t's close only:

    * ``ret_{1,5,20,60}d``: log close-to-close return over that many days
    * ``vol_20d``: sample standard deviation of the last 20 daily log returns
    * ``volume_change``: log(volume_t / mean of the last 20 volumes)

    The first 60 days are dropped as warm-up. Zero-volume bars are kept in the
    data, but they make ``volume_change`` infinite, so they raise an error
    instead of being silently replaced.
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
