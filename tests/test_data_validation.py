"""Rules enforced by validate_ohlcv, one rejection per rule.

Every stage that takes market data validates it first, because a gap, a
duplicate, a NaN or an inverted candle would otherwise flow quietly into
returns, costs and rewards. Each _mutation helper below breaks a valid
frame in exactly one way, and REJECTED pairs it with the message that
proves the intended rule (and not an earlier one) fired.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from advisor.data.validation import validate_ohlcv
from tests.helpers import daily_index, market_frame, ohlc, random_market

BTC_FIRST_ROW = 0

# Each mutation turns the valid frame into one that breaks exactly one rule.
# Rows 0-3 are BTC and rows 4-7 are ETH.


def _drop_volume_column(data: pd.DataFrame) -> pd.DataFrame:
    """Remove the volume column so a required field is absent."""
    return data.drop(columns="volume")


def _empty(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the columns but remove every row."""
    return data.iloc[0:0]


def _nan_close(data: pd.DataFrame) -> pd.DataFrame:
    """Blank one close price, as a failed download might leave it."""
    data.loc[BTC_FIRST_ROW, "close"] = np.nan
    return data


def _missing_timestamp(data: pd.DataFrame) -> pd.DataFrame:
    """Blank one timestamp, so a bar has no day."""
    data.loc[BTC_FIRST_ROW, "timestamp"] = pd.NaT
    return data


def _naive_timestamps(data: pd.DataFrame) -> pd.DataFrame:
    """Drop the timezone, leaving times whose zone would have to be guessed."""
    data["timestamp"] = data["timestamp"].dt.tz_localize(None)
    return data


def _shanghai_timestamps(data: pd.DataFrame) -> pd.DataFrame:
    """Express the bar times in UTC+8 instead of UTC."""
    # Same instants, so only the zone is wrong.
    data["timestamp"] = data["timestamp"].dt.tz_convert("Asia/Shanghai")
    return data


def _one_hour_late(data: pd.DataFrame) -> pd.DataFrame:
    """Move every bar from 00:00 to 01:00 UTC, so none is a daily open."""
    data["timestamp"] += pd.Timedelta(hours=1)
    return data


def _unknown_symbol(data: pd.DataFrame) -> pd.DataFrame:
    """Rename ETH to SOL, so the coin set is not the expected pair."""
    data["symbol"] = data["symbol"].replace({"ETH/USDT": "SOL/USDT"})
    return data


def _without_eth(data: pd.DataFrame) -> pd.DataFrame:
    """Keep BTC only, so one of the two coins is missing."""
    return data[data["symbol"] != "ETH/USDT"]


def _duplicated_row(data: pd.DataFrame) -> pd.DataFrame:
    """Repeat the first BTC bar, so one coin has two rows for a day."""
    return pd.concat([data, data.iloc[[0]]], ignore_index=True)


def _text_close(data: pd.DataFrame) -> pd.DataFrame:
    """Store close as strings, as a careless CSV read might."""
    data["close"] = data["close"].astype(str)
    return data


def _set(column: str, value: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Build a mutation that overwrites one cell of the first BTC row."""

    def mutate(data: pd.DataFrame) -> pd.DataFrame:
        """Write value into column of the first BTC row."""
        data.loc[BTC_FIRST_ROW, column] = value
        return data

    return mutate


def _high_below_open_and_close(data: pd.DataFrame) -> pd.DataFrame:
    """Drop one high to the low, below both open and close (impossible bar)."""
    data.loc[BTC_FIRST_ROW, "high"] = data.loc[BTC_FIRST_ROW, "low"]
    return data


def _low_above_open_and_close(data: pd.DataFrame) -> pd.DataFrame:
    """Lift one low to the high, above both open and close (impossible bar)."""
    data.loc[BTC_FIRST_ROW, "low"] = data.loc[BTC_FIRST_ROW, "high"]
    return data


def _missing_day(data: pd.DataFrame) -> pd.DataFrame:
    """Remove the second day for both coins, leaving a gap in the calendar."""
    # Both coins lose the same day, so they stay aligned with each other and
    # only the gap check can reject it. The gap is interior: removing the
    # first or last day would just shorten the range.
    second_day = data["timestamp"] == data["timestamp"].iloc[1]
    return data[~second_day]


def _eth_shifted_a_day(data: pd.DataFrame) -> pd.DataFrame:
    """Shift ETH one day later: each calendar is gap-free but they differ."""
    data.loc[data["symbol"] == "ETH/USDT", "timestamp"] += pd.Timedelta(days=1)
    return data


def _eth_one_day_shorter(data: pd.DataFrame) -> pd.DataFrame:
    """Drop ETH's last day, so each calendar is gap-free but they differ."""
    # ETH is the second block of the frame, so the last row is its last day.
    return data.iloc[:-1]


# Case id -> (mutation, regular expression for the expected message). The
# message is matched, not just the exception type, so each case proves that
# its own rule fired rather than some earlier check.
REJECTED = {
    "missing column": (_drop_volume_column, "missing columns"),
    "empty": (_empty, "must not be empty"),
    "nan price": (_nan_close, "missing values"),
    "missing timestamp": (_missing_timestamp, "missing values"),
    "naive timestamps": (_naive_timestamps, "must use UTC"),
    "non-UTC zone": (_shanghai_timestamps, "must use UTC"),
    "not at midnight": (_one_hour_late, "UTC midnight"),
    "unknown symbol": (_unknown_symbol, "symbols must be exactly"),
    "one coin only": (_without_eth, "symbols must be exactly"),
    "duplicate row": (_duplicated_row, "duplicate timestamps"),
    "text price": (_text_close, "must be numeric"),
    "infinite volume": (_set("volume", np.inf), "must be finite"),
    # -inf is also non-positive, so this pins that infinities are reported as
    # such and not as a price problem.
    "negative infinite open": (_set("open", -np.inf), "must be finite"),
    "zero price": (_set("close", 0.0), "OHLC prices must be positive"),
    "negative price": (_set("open", -1.0), "OHLC prices must be positive"),
    "high below close": (_high_below_open_and_close, r"max\(open, close\)"),
    "low above open": (_low_above_open_and_close, r"min\(open, close\)"),
    "negative volume": (_set("volume", -1.0), "volume must be non-negative"),
    "missing day": (_missing_day, "missing daily bars"),
    "coins on different dates": (_eth_shifted_a_day, "aligned"),
    "eth shorter than btc": (_eth_one_day_shorter, "aligned"),
}


@pytest.mark.parametrize(
    ("mutate", "message"), REJECTED.values(), ids=REJECTED.keys()
)
def test_validate_ohlcv_rejects_invalid_data(mutate, message) -> None:
    """Each broken rule is rejected with the message naming that rule.

    The parameter axis is the rule under test (see REJECTED). Accepting
    malformed bars would let them flow quietly into returns and costs.
    """
    # Four days keep the frame tiny while leaving interior days for the
    # gap mutation to remove.
    data = mutate(random_market(4))

    with pytest.raises(ValueError, match=message):
        validate_ohlcv(data)


def test_validate_ohlcv_ignores_row_order_and_extra_columns() -> None:
    """Row order and extra columns are accepted and the input is untouched.

    Callers pass their working frame, so validation must not sort or
    normalise it in place.
    """
    data = random_market(4)
    data["note"] = "kept"
    # The generated frame is already sorted; a shuffle removes that crutch.
    shuffled = data.sample(frac=1, random_state=0)
    before = shuffled.copy()

    validate_ohlcv(shuffled)

    pd.testing.assert_frame_equal(shuffled, before)


def test_validate_ohlcv_accepts_boundary_values() -> None:
    """Legal extremes (flat candles, zero volume) are not rejected.

    Strict inequalities would wrongly refuse real quiet days.
    """
    # Flat candles touch their high and low, and a day may have no trades.
    prices = ohlc([10.0, 10.0, 11.0], [10.0, 11.0, 10.0], widen=0.0)
    data = market_frame(daily_index(3), prices, prices, volume=0.0)

    validate_ohlcv(data)
