"""Tests for measuring the real half-spread from Binance trade files.

Nothing here touches the network: a fake fetcher serves zips of synthetic
trades whose true half-spread is known, together with the SHA-256 files that
Binance publishes beside real ones.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advisor.analysis.slippage_calibration import (
    BASE_URL,
    download_trades,
    estimate_half_spread,
    format_calibration,
    read_trades,
    run_slippage_calibration,
    sample_days,
    symbol_code,
    trade_file_url,
)
from advisor.config import WindowConfig, load_config
from advisor.data.snapshot import write_snapshot
from advisor.data.window import DataWindow
from scripts import calibrate_slippage
from tests.helpers import random_market

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "proto.yaml"
GUARD = DataWindow("prototype", date(2019, 8, 17))
DAY = date(2018, 6, 15)


def _trades_zip(
    day: date, half_spread_bps: float, *, seed: int = 0, step: int = 5
) -> bytes:
    """Return a zipped aggregated-trades CSV with a known half-spread.

    Every step seconds the mid price takes a small random step, a taker buys
    at mid * (1 + h) and, half a second later, a taker sells at mid * (1 - h),
    where h is half_spread_bps in basis points. The CSV has Binance's
    layout: no header, millisecond times and buyer_is_maker false for buys.
    """
    rng = np.random.default_rng(seed)
    seconds = np.arange(0, 86_400, step)
    mid = 6000.0 * np.exp(np.cumsum(rng.normal(0, 1e-5, len(seconds))))
    h = half_spread_bps / 1e4
    start_ms = int(
        datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000
    )
    buys = pd.DataFrame(
        {
            "price": mid * (1 + h),
            "time": start_ms + seconds * 1000 + 100,
            "maker": False,
        }
    )
    sells = pd.DataFrame(
        {
            "price": mid * (1 - h),
            "time": start_ms + seconds * 1000 + 600,
            "maker": True,
        }
    )
    trades = pd.concat([buys, sells]).sort_values("time").reset_index()
    frame = pd.DataFrame(
        {
            "agg_id": np.arange(len(trades)),
            "price": trades["price"].round(8),
            "quantity": 0.5,
            "first": np.arange(len(trades)),
            "last": np.arange(len(trades)),
            "time": trades["time"],
            "maker": trades["maker"],
            "best": True,
        }
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            f"trades-{day.isoformat()}.csv",
            frame.to_csv(header=False, index=False),
        )
    return buffer.getvalue()


class FakeBinance:
    """Serves synthetic trade zips and their published checksums.

    The half-spread each pair trades at is given per code (BTCUSDT and so
    on); fetches counts the requests, so caching can be checked.
    """

    def __init__(self, half_spreads: dict[str, float]) -> None:
        """Store the true half-spread of each pair in basis points."""
        self.half_spreads = half_spreads
        self.fetches: list[str] = []
        self.corrupt = False
        # A zip embeds its creation time, so each file is built only once and
        # its checksum always describes the bytes that were served.
        self._bodies: dict[str, bytes] = {}

    def __call__(self, url: str) -> bytes:
        """Return the body for url: a zip, or its .CHECKSUM text."""
        self.fetches.append(url)
        checksum = url.endswith(".CHECKSUM")
        zip_url = url.removesuffix(".CHECKSUM")
        name = zip_url.rsplit("/", 1)[1]
        code = name.split("-")[0]
        if zip_url not in self._bodies:
            day = date.fromisoformat(name.removesuffix(".zip")[-10:])
            self._bodies[zip_url] = _trades_zip(day, self.half_spreads[code])
        body = self._bodies[zip_url]
        digest = hashlib.sha256(body).hexdigest()
        if not checksum:
            return body
        if self.corrupt:
            digest = "0" * 64
        return f"{digest}  {name}\n".encode()


def test_urls_follow_binances_layout():
    """The URL names the pair's code, the data type and the day."""
    assert symbol_code("BTC/USDT") == "BTCUSDT"
    assert trade_file_url("ETH/USDT", DAY) == (
        f"{BASE_URL}/ETHUSDT/ETHUSDT-aggTrades-2018-06-15.zip"
    )


def test_sample_days_are_evenly_spaced_and_include_both_ends():
    """Days are spread evenly over the window, first and last included."""
    days = sample_days(date(2020, 1, 1), date(2020, 1, 31), 4)

    assert days == [
        date(2020, 1, 1),
        date(2020, 1, 11),
        date(2020, 1, 21),
        date(2020, 1, 31),
    ]
    assert sample_days(date(2020, 1, 1), date(2020, 1, 31), 1) == [
        date(2020, 1, 1)
    ]


@pytest.mark.parametrize("count", [0, 1.5, 40])
def test_sample_days_rejects_a_bad_count(count):
    """A non-positive, fractional or too large count is refused."""
    with pytest.raises(ValueError, match="count|fewer days"):
        sample_days(date(2020, 1, 1), date(2020, 1, 31), count)


def test_a_download_is_verified_cached_and_recorded(tmp_path: Path):
    """The zip is checked against its published hash and fetched once.

    A second call reuses the cached pair of files without a request, and the
    provenance holds the URL, the digest of the stored zip and its size.
    """
    fake = FakeBinance({"BTCUSDT": 2.0})

    path, provenance = download_trades(
        "BTC/USDT", DAY, tmp_path, GUARD, fetch=fake
    )
    again_path, again = download_trades(
        "BTC/USDT", DAY, tmp_path, GUARD, fetch=fake
    )

    assert path == again_path
    assert provenance == again
    assert provenance.url == trade_file_url("BTC/USDT", DAY)
    assert provenance.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert provenance.size_bytes == path.stat().st_size
    # One request for the zip and one for its checksum, then nothing.
    assert len(fake.fetches) == 2


def test_a_corrupt_download_is_refused(tmp_path: Path):
    """A zip whose hash differs from the published one is rejected."""
    fake = FakeBinance({"BTCUSDT": 2.0})
    fake.corrupt = True

    with pytest.raises(ValueError, match="checksum mismatch"):
        download_trades("BTC/USDT", DAY, tmp_path, GUARD, fetch=fake)


def test_an_empty_checksum_file_is_refused(tmp_path: Path):
    """A checksum file with no digest cannot verify anything."""

    def fetch(url: str) -> bytes:
        """Serve a zip and an empty checksum file."""
        return b"" if url.endswith(".CHECKSUM") else b"PK"

    with pytest.raises(ValueError, match="checksum file is empty"):
        download_trades("BTC/USDT", DAY, tmp_path, GUARD, fetch=fetch)


def test_the_test_block_is_never_requested(tmp_path: Path):
    """A day on or after the test start is refused before any request."""
    fake = FakeBinance({"BTCUSDT": 2.0})

    with pytest.raises(ValueError, match="test boundary"):
        download_trades(
            "BTC/USDT", date(2019, 8, 17), tmp_path, GUARD, fetch=fake
        )

    assert fake.fetches == []


def test_trades_are_read_with_their_side_and_checked_against_the_day(
    tmp_path: Path,
):
    """Buys have buyer_is_maker false; every trade must be on the day."""
    path = tmp_path / "trades.zip"
    path.write_bytes(_trades_zip(DAY, 2.0))

    trades = read_trades(path, DAY)

    assert list(trades.columns) == ["time", "price", "quantity", "is_buy"]
    assert trades["is_buy"].mean() == pytest.approx(0.5)
    assert trades["time"].dt.tz is not None
    assert trades["time"].iloc[0].date() == DAY
    with pytest.raises(ValueError, match="outside 2018-06-16"):
        read_trades(path, date(2018, 6, 16))


def test_a_zip_without_exactly_one_csv_or_without_trades_is_refused(
    tmp_path: Path,
):
    """Two files, or an empty CSV, is not a trade file."""
    two = tmp_path / "two.zip"
    with zipfile.ZipFile(two, "w") as archive:
        archive.writestr("a.csv", "1,1,1,1,1,1,False,True\n")
        archive.writestr("b.csv", "1,1,1,1,1,1,False,True\n")
    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("a.csv", "")

    with pytest.raises(ValueError, match="exactly one file"):
        read_trades(two, DAY)
    with pytest.raises(ValueError, match="no data|holds no trades"):
        read_trades(empty, DAY)


@pytest.mark.parametrize("half_spread_bps", [1.0, 2.5, 8.0])
def test_the_estimator_recovers_a_known_half_spread(
    tmp_path: Path, half_spread_bps: float
):
    """Buyers pay mid + h and sellers get mid - h: the estimate is h.

    Parametrised over true half-spreads of 1, 2.5 and 8 bp, with a mid price
    that moves a little every few seconds; the result must be within 3%, in
    one-second and ten-second buckets alike.
    """
    path = tmp_path / "trades.zip"
    path.write_bytes(_trades_zip(DAY, half_spread_bps))
    trades = read_trades(path, DAY)

    for seconds in (1, 10):
        estimate = estimate_half_spread(trades, seconds)
        assert estimate.mean_bps == pytest.approx(half_spread_bps, rel=0.03)
        assert estimate.median_bps == pytest.approx(half_spread_bps, rel=0.03)
        assert estimate.trades == len(trades)
    assert estimate_half_spread(trades, 1).buckets > 10_000


def test_buckets_with_one_side_only_are_ignored():
    """A bucket needs both a taker buy and a taker sell to give a spread.

    The first second holds only buys; the second has both at 100.02 and
    99.98, a half-spread of 2 bp, and is the only one that counts.
    """
    base = pd.Timestamp("2018-06-15", tz="UTC")
    trades = pd.DataFrame(
        {
            "time": [
                base + pd.Timedelta(milliseconds=100),
                base + pd.Timedelta(milliseconds=200),
                base + pd.Timedelta(milliseconds=1100),
                base + pd.Timedelta(milliseconds=1200),
            ],
            "price": [100.5, 100.6, 100.02, 99.98],
            "quantity": [1.0, 1.0, 1.0, 1.0],
            "is_buy": [True, True, True, False],
        }
    )

    estimate = estimate_half_spread(trades, 1)

    assert estimate.buckets == 1
    assert estimate.mean_bps == pytest.approx(2.0)


def test_volume_weighting_counts_what_a_large_order_paid():
    """A larger order that walked the book pulls the average up.

    Buys of 1 at 100.00 and 3 at 100.04 average 100.03; the sell is 99.99, a
    half-spread of 2 bp over the mid price.
    """
    base = pd.Timestamp("2018-06-15", tz="UTC")
    trades = pd.DataFrame(
        {
            "time": [base + pd.Timedelta(milliseconds=ms) for ms in (1, 2, 3)],
            "price": [100.00, 100.04, 99.99],
            "quantity": [1.0, 3.0, 4.0],
            "is_buy": [True, True, False],
        }
    )

    buy_vwap, sell = 100.03, 99.99
    expected = (buy_vwap - sell) / (buy_vwap + sell) * 1e4

    assert estimate_half_spread(trades, 1).mean_bps == pytest.approx(expected)


def test_the_estimator_rejects_bad_input():
    """No bucket with both sides, or a bad bucket width, raises."""
    base = pd.Timestamp("2018-06-15", tz="UTC")
    only_buys = pd.DataFrame(
        {
            "time": [base, base + pd.Timedelta(seconds=5)],
            "price": [100.0, 100.1],
            "quantity": [1.0, 1.0],
            "is_buy": [True, True],
        }
    )

    with pytest.raises(ValueError, match="both a taker buy"):
        estimate_half_spread(only_buys, 1)
    with pytest.raises(ValueError, match="bucket_seconds"):
        estimate_half_spread(only_buys, 0)


# Start-of-year window short enough to build a synthetic snapshot for. The
# warm-up is 60 days (2020 is a leap year, so 1 March is day 60).
WINDOW = WindowConfig(
    data_start=date(2020, 1, 1),
    train_start=date(2020, 3, 1),
    train_end=date(2020, 9, 1),
    validation_start=date(2020, 9, 1),
    validation_end=date(2020, 10, 1),
    test_start=date(2020, 10, 1),
)


def test_the_calibration_measures_both_coins_on_training_days_only(
    tmp_path: Path,
):
    """Sampled days lie in the training window and recover each coin's spread.

    The synthetic snapshot, config and trade files are consistent: BTC trades
    at a 2 bp half-spread and ETH at 3 bp. The report must have one row per
    coin and day inside [train_start, train_end), summarise each coin near its
    true value, set it beside the Corwin-Schultz values the model used and
    record every file's URL and hash.
    """
    snapshot_dir = tmp_path / "snapshots"
    market = random_market(274, seed=5, start="2020-01-01")
    snapshot = write_snapshot(
        market, snapshot_dir, date(2020, 10, 5), revision=None
    )
    config = replace(
        load_config(CONFIG_PATH),
        window=WINDOW,
        snapshot_file=snapshot.name,
        slippage_model="fixed_bps",
        slippage_bps=3.0,
    )
    fake = FakeBinance({"BTCUSDT": 2.0, "ETHUSDT": 3.0})

    result = run_slippage_calibration(
        config, snapshot_dir, tmp_path / "cache", n_days=3, fetch=fake
    )

    assert len(result.days) == 6
    days = {row.day for row in result.days}
    assert days == {"2020-03-01", "2020-06-01", "2020-08-31"}
    assert (result.window_start, result.window_end) == (
        "2020-03-01",
        "2020-08-31",
    )
    summaries = {summary.coin: summary for summary in result.summaries}
    assert summaries["btc"].trade_mean_bps == pytest.approx(2.0, rel=0.05)
    assert summaries["eth"].trade_mean_bps == pytest.approx(3.0, rel=0.05)
    for summary in result.summaries:
        assert summary.days == 3
        assert summary.cs_30d_mean_bps > 0
        assert summary.cs_daily_mean_bps >= 0
        assert summary.ratio == pytest.approx(
            summary.cs_30d_mean_bps / summary.trade_mean_bps
        )
    for row in result.days:
        assert row.file.url.startswith(BASE_URL)
        assert len(row.file.sha256) == 64
        assert row.buckets > 1000
        assert row.trade_half_spread_10s_bps > 0
    text = format_calibration(result)
    assert "btc: trades 2.0" in text
    assert "cost per unit of turnover 10.0 fee" in text


def test_the_script_writes_the_report_with_file_hashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """The command prints the comparison and saves JSON with each file hash.

    It runs on the real frozen snapshot and config with a fake downloader, so
    it also shows the sampled days are the real training days.
    """
    output = tmp_path / "report.json"
    fake = FakeBinance({"BTCUSDT": 2.0, "ETHUSDT": 3.0})

    calibrate_slippage.main(
        [
            "--days",
            "2",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output",
            str(output),
        ],
        fetch=fake,
    )

    printed = capsys.readouterr().out
    assert "Half-spread measured from Binance trades" in printed
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert [row["day"] for row in saved["days"][:2]] == [
        "2017-10-16",
        "2019-05-16",
    ]
    assert all(len(row["file"]["sha256"]) == 64 for row in saved["days"])
    assert saved["window_end"] == "2019-05-16"
