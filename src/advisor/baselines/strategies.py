"""Reference strategies run through the shared execution engine.

The buy-and-hold, monthly equal-weight, cash and random-policy references all
use the same advisor.execution.execute_trade_step engine and cost model as the
environment, so their results are comparable with the policy's after fees and
slippage. Like the policy, they decide at the close of day t and fill at the
open of day t+1, or fill_delay days later when a fill delay is configured.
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
    """The cost and timing keyword arguments every reference strategy takes.

    A run builds one from its config and passes it as keyword arguments, so
    every reference pays the same costs and fills on the same schedule as the
    policy. fill_delay is the number of extra days between a decision at the
    close of day t and its fill: 0 fills at the open of t+1, 1 at the open
    of t+2.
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
    """Return BTC buy-and-hold results, entering at the first next open.

    Starting in cash, the strategy decides at the close of dates[0],
    buys 100% BTC at the open of dates[1 + fill_delay] (paying one fee and
    BTC slippage) and then holds. dates must be at least two consecutive UTC
    days covered by market. See :func:`_simulate` for the result frame.

    For Corwin–Schultz slippage, market must include the configured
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
    """Enter 50/50 at the first fill, then rebalance on each month boundary.

    Rebalancing happens at the first open of each calendar month (UTC): the
    decision is taken at the close of the previous month's last day, and
    filled fill_delay days later if a delay is set. Between rebalances the
    portfolio drifts with prices, with no trading. Arguments and result are
    as for :func:`buy_and_hold_btc`.
    """
    # The step's decision is at the close of day i, filled at day i+1's open,
    # so a month change between i and i+1 means the fill is the first open of
    # a new month. None holds (and drifts) through the fill.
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

    targets has one row per decision day (all dates but the last) with the
    target [BTC, ETH] weights chosen at that day's close and filled at the
    next open (fill_delay days later if a delay is set), through the shared
    engine and costs. A row of NaN holds the current portfolio, which still
    drifts with prices. This is how a rule computed from the data, such as
    momentum, is run: build the weights from information up to each close,
    then pass them in.

    Raises:
        ValueError: If targets does not have one row of two weights per
            decision day, or a row is neither all NaN nor a long-or-cash
            weight vector (non-negative and summing to at most 1).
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

    Every array has a row per draw and a column per step (one per date after
    the first); weights has a trailing axis of the two risky assets (BTC,
    ETH). actions holds the integer action chosen at each step (0 cash, 1
    BTC, 2 ETH, 3 half and half). Returns, turnover, costs and weights are
    as in :func:`_simulate`: after fees and slippage, at each day's close.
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

    Each draw starts with one of the environment's four allocations chosen
    uniformly at random. On every later day it draws a fresh uniform action
    with probability switch_probability and otherwise repeats the previous
    one; 1.0 (the default) is a fresh draw every day. Actions are decided at
    the close and filled at the next open (fill_delay days later if a delay
    is set) exactly as the trained policy's are, through the same execution
    engine and costs. The distribution of
    their results is the null a learned policy has to beat. With a switching
    probability matched to how often the policy changes action, the null
    trades about as much as the policy, so beating it is not just a matter of
    trading less. The prices are aligned once, not per draw.

    Raises:
        ValueError: If draws is not a positive int, seed is not a
            non-negative int, switch_probability is not in [0, 1],
            fill_delay is not a non-negative int, or the market and dates
            are invalid (see :func:`_prepare`).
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

    A decision at the close of dates[i] is filled at the open of
    dates[i + 1 + fill_delay]: step s therefore executes the decision of
    step s - fill_delay, priced with the slippage rate known on that
    decision day, and holds (and drifts) while no decision has reached its
    fill yet. Every step is marked at its own close, starting from cash.
    target_for_step(i, dates) returns the target risky weights decided on day
    i, or None to hold. Returns one ExecutionResult per step.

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
    """Run a strategy through the shared execution engine, one step a day.

    Step i decides at the close of dates[i], fills at the open of
    dates[i + 1 + fill_delay] and is marked at each day's close, starting
    from cash (see _execute_path).
    target_for_step(i, dates) returns the target risky weights or
    None to hold. The result has one row per date in dates[1:],
    indexed by that fill date (UTC), with the close-to-close
    portfolio_return after costs, turnover, fee, slippage and
    total_costs of the fill, and cash_weight, btc_weight and
    eth_weight at that day's close.

    Raises:
        ValueError: If dates is not at least two consecutive daily
            rows, market is invalid or does not cover them, the
            slippage rates are undefined for a decision day, or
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
