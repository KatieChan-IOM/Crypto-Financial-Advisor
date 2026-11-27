"""Estimate the real half-spread from Binance's public trade files.

The cost model's primary slippage (a smoothed Corwin-Schultz estimate) is
built from daily highs and lows, and 2017-19 order-book data is not
available, so its level was unverified. Binance publishes every aggregated
trade, flagged by which side was the aggressor, and a taker buy executes at
the ask while a taker sell executes at the bid. Within a short window the
average price paid by buyers minus the average received by sellers is
therefore about the quoted spread, and half of it is the slippage a market
order pays over the mid price.

Only days inside the training window are fetched (and never one on or after
the test start), each file is checked against the SHA-256 that Binance
publishes beside it, and its URL and hash are recorded in the report. This is
an independent check of the level of the cost model, not a source of training
or evaluation data.
"""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from advisor.config import ExperimentConfig
from advisor.costs import slippage_rates
from advisor.data import load_configured_snapshot
from advisor.data.validation import MARKET_SYMBOLS
from advisor.data.window import DataWindow

BASE_URL = "https://data.binance.vision/data/spot/daily/aggTrades"
BPS = 1e4
TRADE_COLUMNS = (
    "agg_id",
    "price",
    "quantity",
    "first_id",
    "last_id",
    "time_ms",
    "buyer_is_maker",
    "best_match",
)
# One-second buckets pair a buy and a sell close enough in time that the mid
# price has barely moved; ten seconds is the robustness check.
PRIMARY_BUCKET_SECONDS = 1
CHECK_BUCKET_SECONDS = 10
DEFAULT_SAMPLE_DAYS = 12
FetchBytes = Callable[[str], bytes]


def fetch_bytes(url: str) -> bytes:
    """Return the body of an HTTPS GET request (the live download)."""
    with urllib.request.urlopen(url, timeout=120) as response:
        body: bytes = response.read()
    return body


def symbol_code(symbol: str) -> str:
    """Return Binance's code for a pair, e.g. BTCUSDT for BTC/USDT."""
    return symbol.replace("/", "")


def trade_file_url(symbol: str, day: date) -> str:
    """Return the URL of a day's aggregated-trades zip for a pair."""
    code = symbol_code(symbol)
    return f"{BASE_URL}/{code}/{code}-aggTrades-{day.isoformat()}.zip"


@dataclass(frozen=True)
class TradeFile:
    """Provenance of one downloaded file: where it came from and its hash.

    sha256 is the digest of the zip as stored, and it matched the digest
    Binance publishes in the .CHECKSUM file beside it.
    """

    url: str
    sha256: str
    size_bytes: int


def _published_digest(checksum_text: str) -> str:
    """Return the SHA-256 digest from the text of a .CHECKSUM file."""
    tokens = checksum_text.split()
    if not tokens:
        raise ValueError("checksum file is empty")
    return tokens[0].lower()


def download_trades(
    symbol: str,
    day: date,
    cache_dir: Path,
    window: DataWindow,
    *,
    fetch: FetchBytes = fetch_bytes,
) -> tuple[Path, TradeFile]:
    """Download (or reuse) a day's trade zip and verify its checksum.

    The file lands in cache_dir under its Binance name together with its
    .CHECKSUM file; a cached copy is verified again and not fetched twice.
    window refuses any day on or after the test start before any request.

    Raises:
        ValueError: If window refuses the day, or the zip's SHA-256 differs
            from the published one.
    """
    window.ensure_allowed(day)
    url = trade_file_url(symbol, day)
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / Path(url).name
    checksum_path = zip_path.with_name(f"{zip_path.name}.CHECKSUM")
    if not (zip_path.exists() and checksum_path.exists()):
        zip_path.write_bytes(fetch(url))
        checksum_path.write_text(
            fetch(f"{url}.CHECKSUM").decode("utf-8"), encoding="utf-8"
        )
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    published = _published_digest(checksum_path.read_text(encoding="utf-8"))
    if digest != published:
        raise ValueError(f"checksum mismatch for {zip_path.name}")
    return zip_path, TradeFile(
        url=url, sha256=digest, size_bytes=zip_path.stat().st_size
    )


def read_trades(zip_path: Path, day: date) -> pd.DataFrame:
    """Read a day's trades as a frame of time, price, quantity and side.

    time is UTC. is_buy is true for a taker buy (the buyer was not the
    maker), which executes at the ask, and false for a taker sell, which
    executes at the bid. Binance's CSV has no header and stamps trades in
    milliseconds in this period.

    Raises:
        ValueError: If the zip does not hold one CSV, it is empty, or a trade
            lies outside the given UTC day.
    """
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError(f"{zip_path.name} must hold exactly one file")
        with archive.open(names[0]) as stream:
            raw = pd.read_csv(
                stream,
                header=None,
                names=list(TRADE_COLUMNS),
                usecols=["price", "quantity", "time_ms", "buyer_is_maker"],
                dtype={"buyer_is_maker": bool},
            )
    if raw.empty:
        raise ValueError(f"{zip_path.name} holds no trades")
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    first_ms = int(start.timestamp() * 1000)
    last_ms = int((start + timedelta(days=1)).timestamp() * 1000)
    if raw["time_ms"].min() < first_ms or raw["time_ms"].max() >= last_ms:
        raise ValueError(f"{zip_path.name} has trades outside {day}")
    return pd.DataFrame(
        {
            "time": pd.to_datetime(raw["time_ms"], unit="ms", utc=True),
            "price": raw["price"].astype(float),
            "quantity": raw["quantity"].astype(float),
            "is_buy": ~raw["buyer_is_maker"],
        }
    )


@dataclass(frozen=True)
class SpreadEstimate:
    """A day's half-spread estimate from trades, in basis points of price.

    mean_bps and median_bps are over the buckets in which both a taker buy
    and a taker sell occurred (buckets can be negative when the price drifts
    across the bucket; they are kept so the mean is not biased upwards).
    buckets is how many such buckets there were and trades the day's trade
    count.
    """

    mean_bps: float
    median_bps: float
    buckets: int
    trades: int


def estimate_half_spread(
    trades: pd.DataFrame, bucket_seconds: int
) -> SpreadEstimate:
    """Estimate the half-spread from trades bucketed by bucket_seconds.

    In each bucket with at least one taker buy and one taker sell, the
    estimate is (buy VWAP - sell VWAP) / (buy VWAP + sell VWAP), which is half
    the quoted spread over the mid price. Volume-weighting makes a large order
    that walked the book count for what it paid. The mean and median over
    buckets are returned in basis points.

    Raises:
        ValueError: If bucket_seconds is not a positive int, or no bucket
            holds both sides.
    """
    if type(bucket_seconds) is not int or bucket_seconds < 1:
        raise ValueError("bucket_seconds must be a positive integer")
    bucket = trades["time"].dt.floor(f"{bucket_seconds}s")
    value = trades["price"] * trades["quantity"]
    sides = pd.DataFrame(
        {
            "bucket": bucket,
            "is_buy": trades["is_buy"],
            "value": value,
            "quantity": trades["quantity"],
        }
    )
    grouped = sides.groupby(["bucket", "is_buy"])[["value", "quantity"]].sum()
    vwap = (grouped["value"] / grouped["quantity"]).unstack("is_buy")
    # A day with trades on one side only would otherwise lack a column.
    both = vwap.reindex(columns=[True, False]).dropna()
    if both.empty:
        raise ValueError("no bucket holds both a taker buy and a taker sell")
    half = (both[True] - both[False]) / (both[True] + both[False]) * BPS
    return SpreadEstimate(
        mean_bps=float(half.mean()),
        median_bps=float(half.median()),
        buckets=len(half),
        trades=len(trades),
    )


@dataclass(frozen=True)
class DaySpread:
    """One coin's spread estimates for one day, beside the daily-bar model.

    trade_half_spread_bps and trade_half_spread_10s_bps are the one-second
    and ten-second trade estimates (mean over buckets). cs_30d_bps is the
    config's smoothed Corwin-Schultz half-spread for that day and
    cs_daily_bps the daily-floored (window 1) stress version, both known at
    that day's close.
    """

    coin: str
    day: str
    trades: int
    buckets: int
    trade_half_spread_bps: float
    trade_half_spread_10s_bps: float
    cs_30d_bps: float
    cs_daily_bps: float
    file: TradeFile


@dataclass(frozen=True)
class CoinSummary:
    """Summary over the sampled days of one coin, in basis points.

    trade_mean_bps is the average of the daily trade estimates and the
    min/max their range; cs_30d_mean_bps is the average of the
    Corwin-Schultz values on the same days, and ratio their quotient (how many
    times larger the model's half-spread is than the measured one).
    """

    coin: str
    days: int
    trade_mean_bps: float
    trade_min_bps: float
    trade_max_bps: float
    cs_30d_mean_bps: float
    cs_daily_mean_bps: float
    ratio: float


@dataclass(frozen=True)
class SlippageCalibration:
    """The measured half-spreads, the model's values and the files used."""

    fee_rate: float
    window_start: str
    window_end: str
    days: list[DaySpread]
    summaries: list[CoinSummary]


def sample_days(first: date, last: date, count: int) -> list[date]:
    """Return count evenly spaced days from first to last inclusive.

    Raises:
        ValueError: If count is not a positive int, or the range holds fewer
            days than count.
    """
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    span = (last - first).days + 1
    if span < count:
        raise ValueError("the window holds fewer days than were requested")
    offsets = np.linspace(0, span - 1, count).round().astype(int)
    return [first + timedelta(days=int(offset)) for offset in offsets]


def run_slippage_calibration(
    config: ExperimentConfig,
    snapshot_dir: str | Path,
    cache_dir: Path,
    *,
    n_days: int = DEFAULT_SAMPLE_DAYS,
    fetch: FetchBytes = fetch_bytes,
) -> SlippageCalibration:
    """Measure the half-spread on n_days evenly spaced training days.

    For each day and coin this downloads the trade file, estimates the
    half-spread and reads the Corwin-Schultz values the cost model used that
    day from the verified snapshot. The days lie in
    [train_start, train_end), so nothing from validation or test is touched.
    """
    window = config.window
    snapshot = load_configured_snapshot(config, snapshot_dir)
    guard = DataWindow(config.phase, window.test_start)
    days = sample_days(
        window.train_start, window.train_end - timedelta(days=1), n_days
    )
    rates = _corwin_schultz_rates(snapshot, config.slippage_window)
    rows: list[DaySpread] = []
    for symbol in MARKET_SYMBOLS:
        for day in days:
            path, provenance = download_trades(
                symbol, day, cache_dir, guard, fetch=fetch
            )
            rows.append(
                _day_spread(
                    symbol, day, read_trades(path, day), rates, provenance
                )
            )
    return SlippageCalibration(
        fee_rate=config.fee_rate,
        window_start=window.train_start.isoformat(),
        window_end=(window.train_end - timedelta(days=1)).isoformat(),
        days=rows,
        summaries=[
            _coin_summary(_coin(symbol), rows) for symbol in MARKET_SYMBOLS
        ],
    )


def _coin(symbol: str) -> str:
    """Return the lower-case coin of a market symbol: BTC/USDT -> btc."""
    return symbol.split("/")[0].lower()


def _corwin_schultz_rates(
    snapshot: pd.DataFrame, slippage_window: int
) -> dict[tuple[str, str], pd.Series]:
    """Return the Corwin-Schultz rates the cost model used, per coin.

    Keys are (symbol, "30d") for the configured window and
    (symbol, "daily") for a one-day window.
    """
    rates = {}
    for symbol in MARKET_SYMBOLS:
        bars = snapshot[snapshot["symbol"] == symbol].set_index("timestamp")
        bars = bars.sort_index()
        for label, length in (("30d", slippage_window), ("daily", 1)):
            rates[symbol, label] = slippage_rates(
                bars["high"], bars["low"], "corwin_schultz", window=length
            )
    return rates


def _day_spread(
    symbol: str,
    day: date,
    trades: pd.DataFrame,
    rates: dict[tuple[str, str], pd.Series],
    provenance: TradeFile,
) -> DaySpread:
    """Compare one day's measured half-spread with the model's estimates."""
    primary = estimate_half_spread(trades, PRIMARY_BUCKET_SECONDS)
    check = estimate_half_spread(trades, CHECK_BUCKET_SECONDS)
    stamp = pd.Timestamp(day, tz="UTC")
    return DaySpread(
        coin=_coin(symbol),
        day=day.isoformat(),
        trades=primary.trades,
        buckets=primary.buckets,
        trade_half_spread_bps=primary.mean_bps,
        trade_half_spread_10s_bps=check.mean_bps,
        cs_30d_bps=float(rates[symbol, "30d"].loc[stamp]) * BPS,
        cs_daily_bps=float(rates[symbol, "daily"].loc[stamp]) * BPS,
        file=provenance,
    )


def _coin_summary(coin: str, rows: list[DaySpread]) -> CoinSummary:
    """Summarise one coin's days: measured range and the model's means.

    ratio is the mean 30-day Corwin-Schultz estimate over the mean
    measured half-spread.
    """
    mine = [row for row in rows if row.coin == coin]
    trade = np.array([row.trade_half_spread_bps for row in mine])
    cs_30d_mean = float(np.mean([row.cs_30d_bps for row in mine]))
    return CoinSummary(
        coin=coin,
        days=len(mine),
        trade_mean_bps=float(trade.mean()),
        trade_min_bps=float(trade.min()),
        trade_max_bps=float(trade.max()),
        cs_30d_mean_bps=cs_30d_mean,
        cs_daily_mean_bps=float(np.mean([row.cs_daily_bps for row in mine])),
        ratio=float(cs_30d_mean / trade.mean()),
    )


def format_calibration(result: SlippageCalibration) -> str:
    """Return the calibration as a plain-text report."""
    lines = [
        "Half-spread measured from Binance trades on training days "
        f"({result.window_start} to {result.window_end}), against the "
        "Corwin-Schultz values the cost model used (bp of price):",
    ]
    for summary in result.summaries:
        lines.append(
            f"  {summary.coin}: trades {summary.trade_mean_bps:.2f} "
            f"(days {summary.trade_min_bps:.2f} to "
            f"{summary.trade_max_bps:.2f}), Corwin-Schultz 30-day "
            f"{summary.cs_30d_mean_bps:.1f}, daily "
            f"{summary.cs_daily_mean_bps:.1f}; the model is "
            f"{summary.ratio:.0f}x the measurement over {summary.days} days"
        )
    fee_bps = result.fee_rate * BPS
    for summary in result.summaries:
        lines.append(
            f"  {summary.coin}: cost per unit of turnover {fee_bps:.1f} fee + "
            f"{summary.trade_mean_bps:.2f} measured slippage = "
            f"{fee_bps + summary.trade_mean_bps:.1f} bp, against "
            f"{fee_bps + summary.cs_30d_mean_bps:.1f} bp in the model"
        )
    return "\n".join(lines)
