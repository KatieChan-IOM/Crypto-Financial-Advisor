"""Reference strategies run through the shared execution engine.

The buy-and-hold, monthly equal-weight (and any monthly static mix), cash
and random-policy references
all use advisor.execution.execute_trade_step and the same cost model as
the environment, so their results compare with the policy's after fees
and slippage. Like the policy, they decide at the close of day t and fill
at the open of t+1, or fill_delay days later.

Random-policy null
    random_policy_draws gives the distribution a learned policy has to
    beat. With switch_probability matched to how often the policy changes
    action, the null trades about as much as the policy, so beating it is
    not just a matter of trading less.

Corwin-Schultz slippage needs the estimation warm-up in market before the
first requested date.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import pandas as pd

from advisor.config import SlippageModel
from advisor.costs import slippage_rates
from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv
from advisor.execution import (
    ACTION_WEIGHTS,
    ExecutionResult,
    execute_trade_step,
)


class ExecutionSettings(TypedDict):
    """Cost and timing keyword arguments every reference strategy takes.

    A run builds one from its config and passes it as keyword arguments, so
    every reference pays the policy's costs on the policy's fill schedule.
    fill_delay is the extra days between a decision at close t and its
    fill: 0 fills at open t+1, 1 at open t+2.
    """

    fee_rate: float
    slippage_model: SlippageModel
    slippage_bps: float
    slippage_window: int
    fill_delay: int


def buy_and_hold_btc(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    fee_rate: float = 0.001,
    slippage_model: SlippageModel = "none",
    slippage_bps: float = 5.0,
    slippage_window: int = 30,
    fill_delay: int = 0,
) -> pd.DataFrame:
    """Return BTC buy-and-hold results, entering at the first fill.

    Starts in cash, decides at the close of dates[0], buys 100% BTC at the
    open of dates[1 + fill_delay] (one fee plus slippage) and then holds.

    Args:
        market: Long OHLCV data covering dates.
        dates: At least two consecutive UTC days.

    Returns:
        The daily result frame described in _simulate.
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
        fill_delay=fill_delay,
    )


def monthly_equal_weight(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    fee_rate: float = 0.001,
    slippage_model: SlippageModel = "none",
    slippage_bps: float = 5.0,
    slippage_window: int = 30,
    fill_delay: int = 0,
) -> pd.DataFrame:
    """Enter 50/50 at the first fill, then rebalance at each month start.

    Each rebalance is decided at the close of a month's last day and filled
    at the next open (later with a fill delay); between rebalances the
    portfolio drifts. Arguments and result are as for buy_and_hold_btc.
    """
    return monthly_static_mix(
        market,
        dates,
        np.array([0.5, 0.5]),
        fee_rate=fee_rate,
        slippage_model=slippage_model,
        slippage_bps=slippage_bps,
        slippage_window=slippage_window,
        fill_delay=fill_delay,
    )


def monthly_static_mix(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    weights: np.ndarray,
    *,
    fee_rate: float = 0.001,
    slippage_model: SlippageModel = "none",
    slippage_bps: float = 5.0,
    slippage_window: int = 30,
    fill_delay: int = 0,
) -> pd.DataFrame:
    """Hold fixed [BTC, ETH] weights, rebalanced at each month start.

    The rest is cash. With a policy's average holdings this is an
    exposure-matched reference: the same average risk, but no timing, so
    beating it is evidence of timing rather than of holding less of a
    rising coin. Timing is as in monthly_equal_weight.

    Raises:
        ValueError: Unless weights is two non-negative values summing to at
            most 1.
    """
    target = np.asarray(weights, dtype=float)
    if (
        target.shape != (2,)
        or not np.isfinite(target).all()
        or (target < 0).any()
        or target.sum() > 1 + 1e-9
    ):
        raise ValueError("weights must be two long-or-cash [BTC, ETH] weights")
    # The step's decision is at the close of day i, filled at day i+1's open,
    # so a month change between i and i+1 means the fill is the first open of
    # a new month. None holds (and drifts) through the fill.
    return _simulate(
        market,
        dates,
        target_for_step=lambda i, all_dates: (
            target.copy()
            if i == 0 or all_dates[i + 1].month != all_dates[i].month
            else None
        ),
        fee_rate=fee_rate,
        slippage_model=slippage_model,
        slippage_bps=slippage_bps,
        slippage_window=slippage_window,
        fill_delay=fill_delay,
    )


def buy_and_hold_eth(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    fee_rate: float = 0.001,
    slippage_model: SlippageModel = "none",
    slippage_bps: float = 5.0,
    slippage_window: int = 30,
    fill_delay: int = 0,
) -> pd.DataFrame:
    """Return ETH buy-and-hold results, entering at the first next open.

    The same as :func:`buy_and_hold_btc` with ETH: a one-asset reference that
    shows how much of the policy's result is just which coin it held.
    """
    return _simulate(
        market,
        dates,
        target_for_step=lambda _i, _dates: np.array([0.0, 1.0]),
        fee_rate=fee_rate,
        slippage_model=slippage_model,
        slippage_bps=slippage_bps,
        slippage_window=slippage_window,
        fill_delay=fill_delay,
    )


def hold_cash(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    fee_rate: float = 0.001,
    slippage_model: SlippageModel = "none",
    slippage_bps: float = 5.0,
    slippage_window: int = 30,
    fill_delay: int = 0,
) -> pd.DataFrame:
    """Return the results of never investing: zero return, cost and turnover.

    The floor any strategy has to beat to be worth following. Its Sharpe
    ratio is undefined (no variance), so only its return and drawdown are
    meaningful.
    """
    return _simulate(
        market,
        dates,
        target_for_step=lambda _i, _dates: np.zeros(2),
        fee_rate=fee_rate,
        slippage_model=slippage_model,
        slippage_bps=slippage_bps,
        slippage_window=slippage_window,
        fill_delay=fill_delay,
    )


def scheduled_allocation(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    targets: np.ndarray,
    *,
    fee_rate: float = 0.001,
    slippage_model: SlippageModel = "none",
    slippage_bps: float = 5.0,
    slippage_window: int = 30,
    fill_delay: int = 0,
) -> pd.DataFrame:
    """Return the results of following a fixed schedule of target weights.

    This is how a rule computed from the data, such as momentum, is run:
    build the weights from information up to each close, then pass them in.

    Args:
        targets: One row of [BTC, ETH] target weights per decision day (all
            dates but the last), filled at the next open. A row of NaN holds
            the current, drifting portfolio.

    Raises:
        ValueError: If targets is not one row of two weights per decision
            day, or a row is neither all NaN nor long-or-cash
            (non-negative, summing to at most 1).
    """
    weights = np.asarray(targets, dtype=float)
    if weights.shape != (len(dates) - 1, 2):
        raise ValueError(
            "targets must have one row of two weights per decision day"
        )
    holds = np.isnan(weights).all(axis=1)
    half_missing = np.isnan(weights).any(axis=1) & ~holds
    # NaN compares false, so held rows are never flagged here.
    not_long_or_cash = (weights < 0).any(axis=1) | (
        weights.sum(axis=1) > 1 + 1e-9
    )
    if (half_missing | not_long_or_cash).any():
        raise ValueError("each target row must be NaN or long-or-cash")
    return _simulate(
        market,
        dates,
        target_for_step=lambda i, _dates: None if holds[i] else weights[i],
        fee_rate=fee_rate,
        slippage_model=slippage_model,
        slippage_bps=slippage_bps,
        slippage_window=slippage_window,
        fill_delay=fill_delay,
    )


@dataclass(frozen=True)
class RandomPolicyDraws:
    """Many random policies run through the shared engine, one row per draw.

    Every array has a row per draw and a column per step (one per date
    after the first). actions holds each step's action (0 cash, 1 BTC,
    2 ETH, 3 half and half); weights adds a trailing [BTC, ETH] axis.
    Returns, turnover, costs and weights are as in _simulate.
    """

    actions: np.ndarray
    daily_returns: np.ndarray
    turnover: np.ndarray
    costs: np.ndarray
    weights: np.ndarray


def _scripted_targets(
    actions: np.ndarray,
) -> Callable[[int, pd.DatetimeIndex], np.ndarray | None]:
    """Return a target_for_step that plays one fixed action per step."""

    def target(step: int, _dates: pd.DatetimeIndex) -> np.ndarray | None:
        """Return the fixed weights for a step."""
        return ACTION_WEIGHTS[actions[step]].copy()

    return target


def random_policy_draws(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    draws: int,
    seed: int,
    switch_probability: float = 1.0,
    fee_rate: float = 0.001,
    slippage_model: SlippageModel = "none",
    slippage_bps: float = 5.0,
    slippage_window: int = 30,
    fill_delay: int = 0,
) -> RandomPolicyDraws:
    """Run draws random policies over dates, seeded by seed.

    Each draw starts with a uniformly random allocation. Every later day it
    draws a fresh uniform action with probability switch_probability, and
    otherwise repeats the previous one (1.0, the default, draws fresh every
    day). Fills, engine and costs are exactly the trained policy's.

    Raises:
        ValueError: If draws is not a positive int, seed is not a
            non-negative int, switch_probability is not in [0, 1],
            fill_delay is not a non-negative int, or the market and dates
            are invalid (see _prepare).
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not 0.0 <= switch_probability <= 1.0:
        raise ValueError("switch_probability must be between 0 and 1")
    prepared = _prepare(
        market,
        dates,
        slippage_model=slippage_model,
        slippage_bps=slippage_bps,
        slippage_window=slippage_window,
    )
    steps = len(prepared.dates) - 1
    rng = np.random.default_rng(seed)
    fresh = rng.integers(0, len(ACTION_WEIGHTS), size=(draws, steps))
    switches = rng.random((draws, steps)) < switch_probability
    # The first step always draws; a held step repeats the latest drawn one.
    switches[:, 0] = True
    latest_draw = np.maximum.accumulate(
        np.where(switches, np.arange(steps), 0), axis=1
    )
    actions = np.take_along_axis(fresh, latest_draw, axis=1)
    returns = np.empty((draws, steps))
    turnover = np.empty((draws, steps))
    costs = np.empty((draws, steps))
    weights = np.empty((draws, steps, 2))
    for draw in range(draws):
        results = _execute_path(
            prepared, _scripted_targets(actions[draw]), fee_rate, fill_delay
        )
        for step, execution in enumerate(results):
            returns[draw, step] = execution.portfolio_return
            turnover[draw, step] = execution.costs.turnover
            costs[draw, step] = execution.costs.total
            weights[draw, step] = execution.weights_at_close
    return RandomPolicyDraws(
        actions=actions,
        daily_returns=returns,
        turnover=turnover,
        costs=costs,
        weights=weights,
    )


@dataclass(frozen=True)
class _Prices:
    """Validated daily prices and slippage rates for a run of decision days.

    dates are the consecutive UTC decision days; prices holds open, high, low
    and close as (len(dates), 2) arrays in MARKET_SYMBOLS order; rates has
    one row per decision day (all dates but the last) with each asset's
    slippage rate, known at that day's close.
    """

    dates: pd.DatetimeIndex
    prices: dict[str, np.ndarray]
    rates: np.ndarray


def _prepare(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    slippage_model: SlippageModel,
    slippage_bps: float,
    slippage_window: int,
) -> _Prices:
    """Validate market and dates and align prices and slippage to the dates.

    Raises:
        ValueError: If dates is not at least two consecutive daily
            rows, market is invalid or does not cover them, or the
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

    # The rate is computed on the full history, not just dates, so the
    # trailing window can use the warm-up bars before dates[0]. Only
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
    return _Prices(dates=dates, prices=prices, rates=rates)


def _execute_path(
    prepared: _Prices,
    target_for_step: Callable[[int, pd.DatetimeIndex], np.ndarray | None],
    fee_rate: float,
    fill_delay: int,
) -> list[ExecutionResult]:
    """Run a strategy through the shared execution engine, one step a day.

    Step s executes the decision of step s - fill_delay (filled at the open
    of dates[s + 1], priced with the slippage known on its decision day)
    and holds, drifting, until a decision reaches its fill. Every step is
    marked at its own close, starting from cash.

    Args:
        target_for_step: Maps (i, dates) to the risky weights decided on
            day i, or None to hold.

    Returns:
        One ExecutionResult per step.

    Raises:
        ValueError: If fill_delay is not a non-negative int.
    """
    if type(fill_delay) is not int or fill_delay < 0:
        raise ValueError("fill_delay must be a non-negative integer")
    prices, rates, dates = prepared.prices, prepared.rates, prepared.dates
    # Start in cash. Each step starts from the previous close's drifted
    # weights, so a held position keeps drifting with prices.
    weights = np.zeros(2, dtype=float)
    results = []
    for index in range(len(dates) - 1):
        decided = index - fill_delay
        execution = execute_trade_step(
            weights,
            target_for_step(decided, dates) if decided >= 0 else None,
            prices["close"][index],
            prices["open"][index + 1],
            prices["close"][index + 1],
            fee_rate,
            rates[max(decided, 0)],
        )
        weights = execution.weights_at_close
        results.append(execution)
    return results


def _simulate(
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    *,
    target_for_step: Callable[[int, pd.DatetimeIndex], np.ndarray | None],
    fee_rate: float,
    slippage_model: SlippageModel,
    slippage_bps: float,
    slippage_window: int,
    fill_delay: int,
) -> pd.DataFrame:
    """Run a strategy and return its daily results as a frame.

    Step i decides at the close of dates[i] and fills at the open of
    dates[i + 1 + fill_delay] (see _execute_path).

    Returns:
        One row per date in dates[1:], indexed by fill date (UTC):
        portfolio_return (close to close, after costs), turnover, fee,
        slippage and total_costs of the fill, and cash_weight, btc_weight
        and eth_weight at that close.

    Raises:
        ValueError: If dates is not at least two consecutive days covered
            by a valid market, slippage is undefined on a decision day, or
            fill_delay is not a non-negative int.
    """
    prepared = _prepare(
        market,
        dates,
        slippage_model=slippage_model,
        slippage_bps=slippage_bps,
        slippage_window=slippage_window,
    )
    rows = []
    for index, execution in enumerate(
        _execute_path(prepared, target_for_step, fee_rate, fill_delay)
    ):
        weights = execution.weights_at_close
        rows.append(
            {
                "date": prepared.dates[index + 1],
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
