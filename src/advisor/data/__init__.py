"""Frozen market data access and validation helpers.

Experiment code reads market data only through the snapshot API re-exported
here: hash-verified Parquet files, sliced explicitly by UTC date. Fetching
from the live exchange (``advisor.data.fetch``) and the ``DataWindow`` guard
(``advisor.data.window``) are deliberately not re-exported.
"""

from advisor.data.snapshot import (
    load_configured_snapshot,
    load_snapshot,
    select_dates,
    write_snapshot,
)
from advisor.data.validation import validate_ohlcv

__all__ = [
    "load_configured_snapshot",
    "load_snapshot",
    "select_dates",
    "validate_ohlcv",
    "write_snapshot",
]
