"""Is there any signal to learn? A training-window check, before any PPO.

A reinforcement learner can only profit from the features if they say
something about the next return, and only if that survives trading costs.
This module measures both on the *training window only* (the validation and
test days are never read for a statistic): the autocorrelation of daily
returns, the rank correlation of every feature with the next day's return, and
what a fixed momentum rule earns with and without costs. The rule has no
fitted parameter, so its training-window result is not an overfit, but it is
exploratory evidence about the data and not a result of the project.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from advisor.baselines import (
    ExecutionSettings,
    buy_and_hold_btc,
    buy_and_hold_eth,
    hold_cash,
    monthly_equal_weight,
    scheduled_allocation,
)
from advisor.config import ExperimentConfig
from advisor.data import load_configured_snapshot, select_dates
from advisor.data.validation import MARKET_SYMBOLS
from advisor.eval import calculate_metrics
from advisor.eval.signal import (
    autocorrelation,
    autocorrelation_band,
    rank_ic,
)
from advisor.eval.stats import (
    cumulative_return,
    default_block_length,
    holm_adjust,
)
from advisor.features.engineering import compute_features, feature_columns

AUTOCORRELATION_LAGS = (1, 2, 3, 4, 5)
IC_BOOTSTRAPS = 999
CHECK_SEED = 0
# The only look-back the 60-day warm-up supports; fixed in advance.
MOMENTUM_FEATURE = "ret_60d"


@dataclass(frozen=True)
class AutocorrelationRow:
    """Autocorrelation of one coin's daily log returns at one lag.

    band is the 95% band around zero expected for white noise.
    """

    coin: str
    lag: int
    autocorrelation: float
    band: float


@dataclass(frozen=True)
class FeatureSignal:
    """Rank IC of one feature with its coin's next-day log return.

    p_value is the approximate bootstrap p-value of the IC and p_holm the
    same adjusted for the number of features tested (Holm).
    """

    feature: str
    ic: float
    standard_error: float
    ci_low: float
    ci_high: float
    p_value: float
    p_holm: float


@dataclass(frozen=True)
class ReferenceResult:
    """One rule's after-cost result on the training days, for reference."""

    strategy: str
    cumulative_return: float
    sharpe: float | None
    turnover: float
    total_costs: float
    time_in_market: float


@dataclass(frozen=True)
class SignalCheck:
    """Everything measured on the training window.

    window_start and window_end are the first and last decision days (ISO
    dates); n_returns is the number of next-day returns used.
    return_correlation is the correlation of BTC and ETH daily log returns.
    """

    window_start: str
    window_end: str
    n_returns: int
    return_correlation: float
    autocorrelations: list[AutocorrelationRow]
    feature_signals: list[FeatureSignal]
    references: list[ReferenceResult]


def _coin(symbol: str) -> str:
    """Return the lower-case coin code of a pair, e.g. btc for BTC/USDT."""
    return symbol.split("/")[0].lower()


def _momentum_targets(features: pd.DataFrame) -> np.ndarray:
    """Return momentum weights, one row per decision day but the last.

    Long each coin whose trailing 60-day log return is positive, split
    equally between the coins that qualify, and cash if neither does. Row t
    uses the feature at the close of decision day t only.
    """
    positive = np.column_stack(
        [
            features[f"{_coin(symbol)}_{MOMENTUM_FEATURE}"].to_numpy() > 0
            for symbol in MARKET_SYMBOLS
        ]
    ).astype(float)
    count = positive.sum(axis=1, keepdims=True)
    weights = np.divide(
        positive, count, out=np.zeros_like(positive), where=count > 0
    )
    return weights[:-1]


def _reference(name: str, frame: pd.DataFrame) -> ReferenceResult:
    """Summarise a strategy frame (see the baselines) as a ReferenceResult."""
    returns = frame["portfolio_return"].to_numpy(dtype=float)
    metrics = calculate_metrics(
        returns,
        frame["turnover"].to_numpy(dtype=float),
        frame["total_costs"].to_numpy(dtype=float),
        frame[["btc_weight", "eth_weight"]].to_numpy(dtype=float),
    )
    return ReferenceResult(
        strategy=name,
        cumulative_return=cumulative_return(returns),
        sharpe=metrics.sharpe,
        turnover=metrics.turnover,
        total_costs=metrics.total_costs,
        time_in_market=metrics.time_in_market,
    )


def check_signals(
    market: pd.DataFrame, config: ExperimentConfig
) -> SignalCheck:
    """Measure signal on the training window of market, using nothing later.

    The last training day is a decision day whose next-day return falls in
    validation, so it is left out of the information coefficients and
    autocorrelations. Reference strategies pay the config's costs.

    Args:
        market: Long OHLCV frame from the snapshot loader.

    Raises:
        ValueError: If the market does not cover the training window.
    """
    window = config.window
    features = select_dates(
        compute_features(market), window.train_start, window.train_end
    )
    training_market = select_dates(market, window.data_start, window.train_end)
    log_closes = (
        training_market.pivot(
            index="timestamp", columns="symbol", values="close"
        )
        .reindex(features.index)
        .loc[:, list(MARKET_SYMBOLS)]
        .transform(np.log)
    )
    log_returns = log_closes.diff().iloc[1:]
    # The return after each decision day; the last training day's falls in
    # validation, so it is dropped.
    forward = log_closes.diff().shift(-1).iloc[:-1]
    return SignalCheck(
        window_start=features.index[0].date().isoformat(),
        window_end=features.index[-1].date().isoformat(),
        n_returns=len(forward),
        return_correlation=float(
            log_returns[MARKET_SYMBOLS[0]].corr(log_returns[MARKET_SYMBOLS[1]])
        ),
        autocorrelations=_autocorrelation_rows(log_returns),
        feature_signals=_feature_signals(features, forward),
        references=_reference_results(training_market, features, config),
    )


def _autocorrelation_rows(
    log_returns: pd.DataFrame,
) -> list[AutocorrelationRow]:
    """Return each coin's autocorrelation at every AUTOCORRELATION_LAGS lag."""
    band = autocorrelation_band(len(log_returns))
    return [
        AutocorrelationRow(
            coin=_coin(symbol),
            lag=lag,
            autocorrelation=autocorrelation(
                log_returns[symbol].to_numpy(), lag
            ),
            band=band,
        )
        for symbol in MARKET_SYMBOLS
        for lag in AUTOCORRELATION_LAGS
    ]


def _feature_signals(
    features: pd.DataFrame, forward: pd.DataFrame
) -> list[FeatureSignal]:
    """Return each feature's rank IC with its coin's next-day log return.

    p-values are Holm-adjusted across all features. The bootstrap is
    seeded with CHECK_SEED, so the result is reproducible.
    """
    block_length = default_block_length(len(forward))
    columns = feature_columns()
    estimates = []
    for column in columns:
        symbol = next(
            symbol
            for symbol in MARKET_SYMBOLS
            if _coin(symbol) == column.split("_")[0]
        )
        estimates.append(
            rank_ic(
                features[column].to_numpy()[:-1],
                forward[symbol].to_numpy(),
                block_length=block_length,
                seed=CHECK_SEED,
                n_boot=IC_BOOTSTRAPS,
            )
        )
    adjusted = holm_adjust(np.array([item.p_value for item in estimates]))
    return [
        FeatureSignal(
            feature=column,
            ic=item.ic,
            standard_error=item.standard_error,
            ci_low=item.ci_low,
            ci_high=item.ci_high,
            p_value=item.p_value,
            p_holm=float(holm),
        )
        for column, item, holm in zip(
            columns, estimates, adjusted, strict=True
        )
    ]


def _reference_results(
    training_market: pd.DataFrame,
    features: pd.DataFrame,
    config: ExperimentConfig,
) -> list[ReferenceResult]:
    """Run the momentum rule (with and without costs) and the baselines.

    Every strategy decides on the training decision days and, except
    momentum_60d_no_costs, pays the config's fee and slippage.
    """
    costs: ExecutionSettings = {
        "fee_rate": config.fee_rate,
        "slippage_model": config.slippage_model,
        "slippage_bps": config.slippage_bps,
        "slippage_window": config.slippage_window,
        "fill_delay": config.fill_delay,
    }
    free: ExecutionSettings = {
        **costs,
        "fee_rate": 0.0,
        "slippage_model": "none",
    }
    targets = _momentum_targets(features)
    dates = pd.DatetimeIndex(features.index)
    return [
        _reference(
            "momentum_60d",
            scheduled_allocation(training_market, dates, targets, **costs),
        ),
        _reference(
            "momentum_60d_no_costs",
            scheduled_allocation(training_market, dates, targets, **free),
        ),
        _reference(
            "buy_and_hold_btc",
            buy_and_hold_btc(training_market, dates, **costs),
        ),
        _reference(
            "buy_and_hold_eth",
            buy_and_hold_eth(training_market, dates, **costs),
        ),
        _reference(
            "equal_weight_btc_eth",
            monthly_equal_weight(training_market, dates, **costs),
        ),
        _reference("cash", hold_cash(training_market, dates, **costs)),
    ]


def run_signal_check(
    config: ExperimentConfig, snapshot_dir: str | Path
) -> SignalCheck:
    """Load the configured snapshot and run check_signals on its training days.

    The loader verifies the snapshot against the manifest and refuses any
    date in the test block; only training days feed a statistic.
    """
    return check_signals(
        load_configured_snapshot(config, snapshot_dir), config
    )


def format_signal_check(check: SignalCheck) -> str:
    """Return the check as a plain-text report, one section per measurement."""
    lines = [
        "Signal check on the training window only "
        f"({check.window_start} to {check.window_end}, "
        f"{check.n_returns} next-day returns). Exploratory; not a result.",
        "BTC/ETH daily log-return correlation: "
        f"{check.return_correlation:.3f}",
        "",
        "Autocorrelation of daily log returns (95% white-noise band shown):",
    ]
    for row in check.autocorrelations:
        flag = " *" if abs(row.autocorrelation) > row.band else ""
        lines.append(
            f"  {row.coin} lag {row.lag}: {row.autocorrelation:+.3f} "
            f"(band +/-{row.band:.3f}){flag}"
        )
    lines += [
        "",
        "Rank IC of each feature with the next-day return "
        "(* = Holm-adjusted p < 0.05):",
    ]
    for signal in check.feature_signals:
        flag = " *" if signal.p_holm < 0.05 else ""
        lines.append(
            f"  {signal.feature:<18} IC {signal.ic:+.3f} "
            f"[{signal.ci_low:+.3f}, {signal.ci_high:+.3f}] "
            f"p={signal.p_value:.3f} Holm p={signal.p_holm:.3f}{flag}"
        )
    lines += [
        "",
        "Fixed rules on the training days (after the config's costs):",
    ]
    for result in check.references:
        sharpe = "n/a" if result.sharpe is None else f"{result.sharpe:+.2f}"
        lines.append(
            f"  {result.strategy:<22} return {result.cumulative_return:+.1%}, "
            f"Sharpe {sharpe}, turnover {result.turnover:.1f}, "
            f"costs {result.total_costs:.1%}, "
            f"in market {result.time_in_market:.0%}"
        )
    return "\n".join(lines)
