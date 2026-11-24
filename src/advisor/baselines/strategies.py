"""Buy-and-hold and monthly equal-weight strategies using shared execution.

Both baselines run through the same ``advisor.execution.execute_trade_step``
engine and cost model as the environment, so their results are comparable
with the policy's after fees and slippage. Like the policy, they decide at
the close of day t and fill at the open of day t+1.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from advisor.config import SlippageModel
from advisor.costs import slippage_rates
from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv
from advisor.execution import execute_trade_step


def buy_and_hold_btc(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    fee_rate: float = 0.001,
    slippage_model: SlippageModel = "none",
    slippage_bps: float = 5.0,
    slippage_window: int = 30,
) -> pd.DataFrame:
    """Return BTC buy-and-hold results, entering at the first next open.

    Starting in cash, the strategy decides at the close of ``dates[0]``,
    buys 100% BTC at the open of ``dates[1]`` (paying one fee and BTC
    slippage) and then holds. ``dates`` must be at least two consecutive UTC
    days covered by ``market``. See :func:`_simulate` for the result frame.

    For Corwin–Schultz slippage, ``market`` must include the configured
    estimation warm-up before the first requested date.
    """
    return _simulate(
        market,
        dates,
        # Re-targeting 100% BTC every day is a no-op after the first fill: a
        # single-asset portfolio does not drift away from its target.
        target_for_step=lambda _i, _dates: np.array([1.0, 0.0]),
        fee_rate=fee_rate,
        slippage_model=slippage_model,
        slippage_bps=slippage_bps,
        slippage_window=slippage_window,
    )


def monthly_equal_weight(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    fee_rate: float = 0.001,
    slippage_model: SlippageModel = "none",
    slippage_bps: float = 5.0,
    slippage_window: int = 30,
) -> pd.DataFrame:
    """Enter 50/50 at the first fill, then rebalance on each month boundary.

    Rebalancing happens at the first open of each calendar month (UTC): the
    decision is taken at the close of the previous month's last day. Between
    rebalances the portfolio drifts with prices, with no trading. Arguments
    and result are as for :func:`buy_and_hold_btc`.
    """
    # The step's decision is at the close of day i, filled at day i+1's open,
    # so a month change between i and i+1 means the fill is the first open of
    # a new month. ``None`` holds (and drifts) through the fill.
    return _simulate(
        market,
        dates,
        target_for_step=lambda i, all_dates: (
            np.array([0.5, 0.5])
            if i == 0 or all_dates[i + 1].month != all_dates[i].month
            else None
        ),
        fee_rate=fee_rate,
        slippage_model=slippage_model,
        slippage_bps=slippage_bps,
        slippage_window=slippage_window,
    )


def _simulate(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    target_for_step: Callable[[int, pd.DatetimeIndex], np.ndarray | None],
    fee_rate: float,
    slippage_model: SlippageModel,
    slippage_bps: float,
    slippage_window: int,
) -> pd.DataFrame:
    """Run a strategy through the shared execution engine, one step a day.

    Step ``i`` decides at the close of ``dates[i]``, fills at the open of
    ``dates[i + 1]`` and is marked at that day's close, starting from cash.
    ``target_for_step(i, dates)`` returns the target risky weights or
    ``None`` to hold. The result has one row per date in ``dates[1:]``,
    indexed by that fill date (UTC), with the close-to-close
    ``portfolio_return`` after costs, ``turnover``, ``fee``, ``slippage`` and
    ``total_costs`` of the fill, and ``cash_weight``, ``btc_weight`` and
    ``eth_weight`` at that day's close.

    Raises:
        ValueError: If ``dates`` is not at least two consecutive daily
            rows, ``market`` is invalid or does not cover them, or the
            slippage rates are undefined for a decision day.
    """
    validate_ohlcv(market)
    dates = pd.DatetimeIndex(dates)
    if (
        len(dates) < 2
        or dates.has_duplicates
        or not dates.is_monotonic_increasing
        or not dates.equals(pd.date_range(dates[0], dates[-1], freq="D"))
    ):
        raise ValueError(
            "dates must contain at least two consecutive daily rows"
        )

    indexed = market.set_index(["timestamp", "symbol"]).sort_index()
    try:
        prices = {
            field: np.column_stack(
                [
                    indexed[field]
                    .unstack("symbol")
                    .reindex(dates)[symbol]
                    .to_numpy(dtype=float)
                    for symbol in MARKET_SYMBOLS
                ]
            )
            for field in ("open", "high", "low", "close")
        }
    except KeyError as exc:
        # Defensive: validate_ohlcv already guarantees both coins.
        raise ValueError("market must cover every requested date") from exc
    # Reindexing leaves NaN for requested dates outside the market's range.
    if any(not np.isfinite(values).all() for values in prices.values()):
        raise ValueError("market must cover every requested date")

    # The rate is computed on the full history, not just ``dates``, so the
    # trailing window can use the warm-up bars before ``dates[0]``. Only
    # dates[:-1] are decision days: the last date is a fill and mark only, so
    # its (possibly undefined) rate is never needed.
    rates_by_symbol = []
    for symbol in MARKET_SYMBOLS:
        symbol_rows = market.loc[market["symbol"] == symbol].sort_values(
            "timestamp"
        )
        rate = slippage_rates(
            symbol_rows["high"],
            symbol_rows["low"],
            slippage_model,
            fixed_bps=slippage_bps,
            window=slippage_window,
        )
        rates_by_symbol.append(
            pd.Series(
                rate.to_numpy(),
                index=symbol_rows["timestamp"],
            )
            .reindex(dates[:-1])
            .to_numpy(dtype=float)
        )
    rates = np.column_stack(rates_by_symbol)
    if not np.isfinite(rates).all():
        raise ValueError(
            "slippage rates are undefined; provide sufficient warm-up data"
        )

    # Start in cash. Each step starts from the previous close's drifted
    # weights, so a held position keeps drifting with prices.
    weights = np.zeros(2, dtype=float)
    rows = []
    for index in range(len(dates) - 1):
        execution = execute_trade_step(
            weights,
            target_for_step(index, dates),
            prices["close"][index],
            prices["open"][index + 1],
            prices["close"][index + 1],
            fee_rate,
            rates[index],
        )
        weights = execution.weights_at_close
        rows.append(
            {
                "date": dates[index + 1],
                "portfolio_return": execution.portfolio_return,
                "turnover": execution.costs.turnover,
                "fee": execution.costs.fee,
                "slippage": execution.costs.slippage,
                "total_costs": execution.costs.total,
                "cash_weight": 1.0 - float(weights.sum()),
                "btc_weight": float(weights[0]),
                "eth_weight": float(weights[1]),
            }
        )
    return pd.DataFrame.from_records(rows).set_index("date")
