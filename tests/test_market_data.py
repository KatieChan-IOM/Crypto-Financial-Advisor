"""Offline tests for the Binance fetcher and the frozen Parquet snapshots.

Fetching is exercised through FakeExchange, ScriptedExchange and
FlakyOnceExchange, stand-ins for the ccxt Binance client. They are passed
to _fetch_symbol directly or installed in place of ccxt by
_install_ccxt, so no test needs the network. Snapshot tests write real
files under tmp_path and cover the
writer (write-once names, revisions, atomic manifest updates, locking), the
loader (hash, footer and manifest checks, the test-block guard) and the
committed snapshots. The snapshot date 2026-11-13 stands for the day the data
was fetched, while the bars themselves date from August 2017.
"""

import hashlib
import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path
from threading import Event, local
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from filelock import FileLock

import advisor.data.fetch as fetch_module
import advisor.data.snapshot as snapshot_module
from advisor.config import load_config
from advisor.data.fetch import _fetch_symbol, fetch_binance_ohlcv
from advisor.data.snapshot import (
    LOCK_NAME,
    MANIFEST_NAME,
    load_snapshot,
    sha256_file,
    write_snapshot,
)
from advisor.data.window import DataWindow
from tests.helpers import daily_index, market_frame

# The Arrow type of the UTC timestamp column that write_snapshot makes.
UTC_TIMESTAMP = pa.timestamp("ns", tz="UTC")


def _sample_data(days: int = 3) -> pd.DataFrame:
    """A valid, tiny two-coin market starting on 2017-08-17.

    Prices rise by one a day and are identical for both coins, which is
    enough for the snapshot tests. 17 August 2017 is the real data start.
    """
    steps = np.arange(days, dtype=float)
    bars = {
        "open": 10.0 + steps,
        "high": 12.0 + steps,
        "low": 9.0 + steps,
        "close": 11.0 + steps,
    }
    return market_frame(
        daily_index(days, "2017-08-17"), bars, bars, volume=1.0
    )


def _candle(day: int) -> list[int]:
    """A candle that opens on 2017-08-<day> at 00:00 UTC."""
    opened = datetime(2017, 8, day, tzinfo=UTC)
    return [int(opened.timestamp() * 1000), 10, 12, 9, 11, 1]


class FakeExchange:
    """Offline stand-in for the ccxt Binance client, with small pages.

    It honours since and the inclusive params["until"] like Binance,
    but returns at most two candles per request whatever limit says, so
    even a three-day interval needs several pages. Every request is recorded
    in calls. Unlike the real client it never fails or rate-limits.
    """

    def __init__(self, candles):
        """Hold the candles to serve and list both coins as available."""
        self.candles = candles
        self.calls = []
        self.markets = {"BTC/USDT": {}, "ETH/USDT": {}}

    def load_markets(self):
        """Return the listed markets, as ccxt's load_markets does."""
        return self.markets

    def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
        """Record the request and return up to two candles in the interval."""
        self.calls.append((symbol, timeframe, since, limit, params))
        return [
            candle
            for candle in self.candles
            if since <= candle[0] <= params["until"]
        ][: min(2, limit)]


class ScriptedExchange:
    """Returns the given pages in turn, ignoring since and until.

    It stands in for a misbehaving exchange, so tests can serve stale,
    late, early-ending or out-of-range candles that a real server would
    not. Once the pages run out it returns an empty page.
    """

    def __init__(self, pages):
        """Hold the pages to serve, in order, and count the requests."""
        self.pages = list(pages)
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
        """Return the next scripted page, or an empty one when exhausted."""
        self.calls += 1
        return self.pages.pop(0) if self.pages else []


class FlakyOnceExchange(FakeExchange):
    """FakeExchange whose first request fails with a network error.

    ConnectionError stands in for ccxt.NetworkError (see
    _install_ccxt). Later requests behave exactly like the parent's.
    """

    def __init__(self, candles):
        """Serve the candles like FakeExchange after one failure."""
        super().__init__(candles)
        self.failures = 1

    def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
        """Raise once, then delegate to FakeExchange.fetch_ohlcv."""
        if self.failures:
            self.failures -= 1
            raise ConnectionError("temporary network failure")
        return super().fetch_ohlcv(symbol, timeframe, since, limit, params)


def _install_ccxt(monkeypatch, exchange) -> None:
    """Make import ccxt return a stub whose binance gives exchange.

    fetch_binance_ohlcv imports ccxt inside the function, so replacing
    the entry in sys.modules is enough and the real package is never
    loaded.
    """
    # NetworkError=ConnectionError makes the fakes' errors count as the
    # transient network errors that the fetcher retries.
    monkeypatch.setitem(
        sys.modules,
        "ccxt",
        SimpleNamespace(
            binance=lambda settings: exchange, NetworkError=ConnectionError
        ),
    )


def _forbid_ccxt_exchange(monkeypatch) -> None:
    """Install a ccxt stub whose exchange constructor fails the test.

    A request that is refused up front must never reach the network.
    """

    def binance(settings):
        """Fail: building an exchange means the request got through."""
        pytest.fail("a refused request must not reach the exchange")

    monkeypatch.setitem(
        sys.modules,
        "ccxt",
        SimpleNamespace(binance=binance, NetworkError=ConnectionError),
    )


def _register_parquet(
    directory: Path, write: Callable[[Path], None]
) -> tuple[Path, Path]:
    """Write a raw Parquet file and a manifest entry carrying its hash.

    This bypasses write_snapshot so tests can craft footers it would
    never produce, while the hash still matches and only the footer checks
    can reject the file.
    """
    snapshot = directory / "raw.parquet"
    write(snapshot)
    manifest_path = directory / MANIFEST_NAME
    entry = {"file": snapshot.name, "sha256": sha256_file(snapshot)}
    manifest_path.write_text(
        json.dumps({"snapshots": [entry]}), encoding="utf-8"
    )
    return snapshot, manifest_path


def _edit_manifest(manifest_path: Path, edit: Callable[[dict], None]) -> None:
    """Apply edit to the first manifest entry and save the manifest.

    The snapshot file is not touched, so its hash stays valid and only the
    edited field can make the loader object.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    edit(manifest["snapshots"][0])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _files_besides_lock(directory: Path) -> set[str]:
    """Names of the files in directory other than the writer's lock file.

    The lock file may remain after any write, so it is left out when
    checking that no partial or temporary files were left behind.
    """
    return {path.name for path in directory.iterdir()} - {LOCK_NAME}


def test_fetch_symbol_paginates_and_excludes_end_date() -> None:
    """Paging covers [start, end) and never returns the end day.

    The fake serves two candles a page, so three days need two requests with
    a shrinking limit (3, then 1). The exchange does hold a candle for
    the exclusive end day, which must not come back.
    """
    start = date(2017, 8, 17)
    end = date(2017, 8, 20)
    timestamps = [
        int(datetime(2017, 8, day, tzinfo=UTC).timestamp() * 1000)
        for day in range(17, 21)
    ]
    candles = [[timestamp, 10, 12, 9, 11, 1] for timestamp in timestamps]
    exchange = FakeExchange(candles)

    result = _fetch_symbol(
        exchange,
        "BTC/USDT",
        start,
        end,
        DataWindow("prototype", date(2017, 8, 20)),
    )

    assert [candle[0] for candle in result] == timestamps[:3]
    assert len(exchange.calls) == 2
    assert [call[3] for call in exchange.calls] == [3, 1]
    assert all(call[1] == "1d" for call in exchange.calls)
    # Binance's until is inclusive, so one millisecond before the end
    # day keeps that day out of every request.
    assert all(
        call[4] == {"until": timestamps[3] - 1} for call in exchange.calls
    )


def test_fetch_symbol_rejects_truncated_history() -> None:
    """History that stops before the last day of the interval is rejected.

    Accepting it would give a short but self-consistent frame and silently
    shrink the research window.
    """
    start = date(2017, 8, 17)
    end = date(2017, 8, 20)
    timestamps = [
        int(datetime(2017, 8, day, tzinfo=UTC).timestamp() * 1000)
        for day in (17, 18)
    ]
    candles = [[timestamp, 10, 12, 9, 11, 1] for timestamp in timestamps]

    with pytest.raises(ValueError, match="does not end on 2017-08-19"):
        _fetch_symbol(
            FakeExchange(candles),
            "BTC/USDT",
            start,
            end,
            DataWindow("prototype", end),
        )


def test_fetch_binance_uses_rate_limiting_and_configured_window(
    monkeypatch,
) -> None:
    """The client is built with rate limiting and asked for daily bars only.

    Both coins are fetched for the configured window and the exclusive end
    day is left out. Without rate limiting a bulk fetch risks a ban.
    """
    start = date(2017, 8, 17)
    end = date(2017, 8, 20)
    timestamps = [
        int(datetime(2017, 8, day, tzinfo=UTC).timestamp() * 1000)
        for day in range(17, 21)
    ]
    candles = [[timestamp, 10, 12, 9, 11, 1] for timestamp in timestamps]
    exchange = FakeExchange(candles)
    options = []
    # Not _install_ccxt: the constructor argument has to be captured to
    # check the rate-limit option. append returns None, so or
    # then yields the exchange.
    monkeypatch.setitem(
        sys.modules,
        "ccxt",
        SimpleNamespace(
            binance=lambda settings: options.append(settings) or exchange,
            NetworkError=ConnectionError,
        ),
    )

    data = fetch_binance_ohlcv(
        start,
        end,
        DataWindow("prototype", end),
    )

    assert options == [{"enableRateLimit": True}]
    # Three days for each of the two coins.
    assert len(data) == 6
    assert data["timestamp"].max() == pd.Timestamp("2017-08-19", tz="UTC")
    assert {call[1] for call in exchange.calls} == {"1d"}
    assert {call[3] for call in exchange.calls} == {1, 3}
    assert all(
        call[4] == {"until": timestamps[3] - 1} for call in exchange.calls
    )


@pytest.mark.parametrize(
    ("pages", "message"),
    [
        ([], "returned no daily candles"),
        # Stale candles from before since are not usable.
        ([[_candle(10), _candle(11)]], "returned no daily candles"),
        ([[_candle(18), _candle(19)]], "does not start on 2017-08-17"),
        # The second page holds only the (excluded) end day.
        ([[_candle(17), _candle(18)], [_candle(20)]], "end on 2017-08-19"),
    ],
    ids=["empty", "stale", "late-start", "early-stop"],
)
def test_fetch_symbol_rejects_incomplete_history(pages, message) -> None:
    """A history that does not span the interval exactly is rejected.

    The parameter axis is the scripted pages the exchange returns: nothing,
    only stale candles, a late start (a coin listed after start) and an
    early stop. Each must fail with its own message, not shrink the window.
    """
    with pytest.raises(ValueError, match=message):
        _fetch_symbol(
            ScriptedExchange(pages),
            "BTC/USDT",
            date(2017, 8, 17),
            date(2017, 8, 20),
            DataWindow("prototype", date(2017, 8, 20)),
        )


def test_fetch_symbol_drops_candles_outside_the_interval() -> None:
    """Candles outside [start, end) are discarded even if served.

    The exchange is not trusted to honour since and until: a stray
    candle on or after the end could be a test-block bar.
    """
    # One day before the start, one on the exclusive end and one after it.
    exchange = ScriptedExchange(
        [[_candle(day) for day in range(16, 22)]],
    )

    result = _fetch_symbol(
        exchange,
        "BTC/USDT",
        date(2017, 8, 17),
        date(2017, 8, 20),
        DataWindow("prototype", date(2017, 8, 20)),
    )

    assert result == [_candle(17), _candle(18), _candle(19)]
    # The filtered page already reaches the end, so no second request is made.
    assert exchange.calls == 1


def test_fetch_symbol_stops_before_requesting_a_test_block_page() -> None:
    """Paging halts before a request that would start in the test block.

    The guard checks every page start, as a second line of defence behind
    the interval check in fetch_binance_ohlcv.
    """
    exchange = FakeExchange([_candle(day) for day in range(17, 21)])

    # _fetch_symbol does not check the interval ends (its caller does),
    # so only the per-page check can stop this fetch at the 19th.
    with pytest.raises(ValueError, match="test boundary"):
        _fetch_symbol(
            exchange,
            "BTC/USDT",
            date(2017, 8, 17),
            date(2017, 8, 20),
            DataWindow("prototype", date(2017, 8, 19)),
        )

    # Only the first page (17th and 18th) was requested.
    assert [call[2] for call in exchange.calls] == [_candle(17)[0]]


@pytest.mark.parametrize(
    ("start", "end", "error", "message"),
    [
        (datetime(2017, 8, 17), date(2017, 8, 20), TypeError, "dates"),
        (date(2017, 8, 17), "2017-08-20", TypeError, "dates"),
        (date(2017, 8, 20), date(2017, 8, 20), ValueError, "earlier"),
        (date(2017, 8, 21), date(2017, 8, 20), ValueError, "earlier"),
        (date(2017, 8, 17), date(2017, 8, 21), ValueError, "test boundary"),
        (date(2017, 8, 20), date(2017, 8, 21), ValueError, "test boundary"),
    ],
)
def test_fetch_binance_refuses_bad_intervals_before_the_exchange(
    monkeypatch, start, end, error, message
) -> None:
    """Bad or test-block intervals are refused before an exchange is built.

    The parameter axis is the defect: a datetime or string boundary, an
    empty or reversed interval, and intervals whose last day (end is
    exclusive) falls on or after the test start of the 20th. A refused
    request must not make any network call.
    """
    _forbid_ccxt_exchange(monkeypatch)

    with pytest.raises(error, match=message):
        fetch_binance_ohlcv(
            start, end, DataWindow("prototype", date(2017, 8, 20))
        )


def test_fetch_binance_rejects_a_coin_that_is_not_listed(monkeypatch) -> None:
    """A coin missing from the exchange's markets raises.

    Returning one coin only would break the two-asset market the rest of the
    pipeline assumes.
    """
    exchange = FakeExchange([_candle(day) for day in range(17, 20)])
    exchange.markets = {"BTC/USDT": {}}
    _install_ccxt(monkeypatch, exchange)

    with pytest.raises(ValueError, match="ETH/USDT is not available"):
        fetch_binance_ohlcv(
            date(2017, 8, 17),
            date(2017, 8, 20),
            DataWindow("prototype", date(2017, 8, 20)),
        )


def test_fetch_binance_retries_network_errors(monkeypatch) -> None:
    """A transient network error is retried and the fetch then succeeds.

    One flaky request must not abort a long snapshot download.
    """
    exchange = FlakyOnceExchange([_candle(day) for day in range(17, 20)])
    _install_ccxt(monkeypatch, exchange)
    # The pause is read at call time, so no real second is spent waiting.
    # The duration is patched rather than sleep: that is bound as a
    # default argument when the fetcher is defined, so patching the module
    # name would have no effect.
    monkeypatch.setattr(fetch_module, "BACKOFF_SECONDS", 0.0)

    data = fetch_binance_ohlcv(
        date(2017, 8, 17),
        date(2017, 8, 20),
        DataWindow("prototype", date(2017, 8, 20)),
    )

    assert len(data) == 6
    # The scripted failure was consumed, so a retry really happened.
    assert exchange.failures == 0


def test_snapshot_revision_preserves_original(tmp_path) -> None:
    """A same-day re-freeze needs revision >= 2 and spares the original.

    The original stays byte-for-byte intact so a config pinned to its hash
    still verifies, and no snapshot name is ever overwritten.
    """
    data = _sample_data()
    original = write_snapshot(data, tmp_path, date(2026, 11, 13))
    original_bytes = original.read_bytes()
    revised = write_snapshot(data, tmp_path, date(2026, 11, 13), revision=2)

    assert revised.name == "binance_1d_20261113_2.parquet"
    assert original.read_bytes() == original_bytes
    with pytest.raises(FileExistsError, match="already exists"):
        write_snapshot(data, tmp_path, date(2026, 11, 13), revision=2)
    # Revision 1 is the unnumbered original, so it cannot be requested.
    with pytest.raises(ValueError, match="revision"):
        write_snapshot(data, tmp_path, date(2026, 11, 13), revision=1)


def test_snapshot_is_hash_verified_and_guarded(tmp_path) -> None:
    """A snapshot round-trips unchanged, then is refused when unsafe.

    It is write-once, refused if its dates reach the test block, and refused
    once its bytes change. The hash check is what makes a result reproducible
    from the frozen file.
    """
    data = _sample_data()
    snapshot = write_snapshot(data, tmp_path, date(2026, 11, 13))
    manifest_path = tmp_path / "snapshot_manifest.json"
    window = DataWindow("prototype", date(2017, 8, 20))

    loaded = load_snapshot(
        snapshot,
        manifest_path,
        window,
        start=date(2017, 8, 17),
        end=date(2017, 8, 20),
    )

    pd.testing.assert_frame_equal(loaded, data)
    with pytest.raises(FileExistsError, match="already exists"):
        write_snapshot(data, tmp_path, date(2026, 11, 13))

    # The requested interval ends on the 18th, which is allowed, but the file
    # holds the 19th, so only the check on the file's own dates refuses it.
    with pytest.raises(ValueError, match="test boundary"):
        load_snapshot(
            snapshot,
            manifest_path,
            DataWindow("prototype", date(2017, 8, 19)),
            start=date(2017, 8, 17),
            end=date(2017, 8, 19),
        )

    # Appended bytes also corrupt the Parquet footer, so a SHA-256 error
    # shows the hash is checked before the file is parsed.
    snapshot.write_bytes(snapshot.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        load_snapshot(
            snapshot,
            manifest_path,
            DataWindow("prototype", date(2017, 8, 20)),
            start=date(2017, 8, 17),
            end=date(2017, 8, 20),
        )


def test_snapshot_interval_requires_coverage_but_returns_all_rows(
    tmp_path,
) -> None:
    """The requested interval is a coverage minimum, not a row filter.

    The whole snapshot comes back, so callers must cut training and
    validation slices explicitly with select_dates to keep them apart.
    """
    data = _sample_data()
    snapshot = write_snapshot(data, tmp_path, date(2026, 11, 13))

    loaded = load_snapshot(
        snapshot,
        tmp_path / "snapshot_manifest.json",
        DataWindow("prototype", date(2017, 8, 20)),
        start=date(2017, 8, 18),
        end=date(2017, 8, 19),
    )

    pd.testing.assert_frame_equal(loaded, data)


def test_guard_checks_metadata_before_loading_rows(
    tmp_path, monkeypatch
) -> None:
    """A snapshot reaching the test block is refused from its footer alone.

    No row may be read first, so test-block data never even enters memory.
    """
    snapshot = write_snapshot(_sample_data(), tmp_path, date(2026, 11, 13))
    manifest_path = tmp_path / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # The manifest now understates the file's end date. The footer guard has
    # to fire before the manifest comparison, so the error is about the test
    # boundary and not about the mismatch.
    manifest["snapshots"][0]["date_range"]["end"] = "2017-08-18"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def reject_read(*args, **kwargs):
        """Fail the test if the loader reads any rows."""
        pytest.fail("Parquet rows must not be loaded before the guard")

    # The loader reads rows only through pd.read_parquet; the footer is
    # inspected with pyarrow, so this patch catches any early row read.
    monkeypatch.setattr(pd, "read_parquet", reject_read)
    with pytest.raises(ValueError, match="test boundary"):
        load_snapshot(
            snapshot,
            manifest_path,
            DataWindow("prototype", date(2017, 8, 19)),
            start=date(2017, 8, 17),
            end=date(2017, 8, 19),
        )


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (date(2017, 8, 16), date(2017, 8, 20)),
        (date(2017, 8, 17), date(2017, 8, 21)),
    ],
)
def test_snapshot_rejects_incomplete_coverage(tmp_path, start, end) -> None:
    """A snapshot that does not cover the requested interval is refused.

    The parameter axis is which side falls short: the request starts a day
    before the file's first day, or ends a day after its last. Using it
    would silently shrink the window the experiment believes it has.
    """
    snapshot = write_snapshot(_sample_data(), tmp_path, date(2026, 11, 13))
    # The test start is the 21st, so the guard passes both requests and only
    # the coverage check can reject them.
    with pytest.raises(ValueError, match="does not cover requested interval"):
        load_snapshot(
            snapshot,
            tmp_path / "snapshot_manifest.json",
            DataWindow("prototype", date(2017, 8, 21)),
            start=start,
            end=end,
        )


def test_snapshot_rejects_missing_timestamp_statistics(
    tmp_path, monkeypatch
) -> None:
    """A file without timestamp min/max statistics is refused unread.

    The guard dates a snapshot from its footer, so without statistics it
    cannot vouch for the rows, and the loader must not fall back to reading
    them first.
    """
    data = _sample_data()
    snapshot = write_snapshot(data, tmp_path, date(2026, 11, 13))
    # Rewrite the file without statistics and refresh the manifest hash, so
    # the integrity check passes and only the missing statistics can fail.
    data.to_parquet(snapshot, index=False, write_statistics=False)
    manifest_path = tmp_path / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["snapshots"][0]["sha256"] = sha256_file(snapshot)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def reject_read(*args, **kwargs):
        """Fail the test if the loader reads any rows."""
        pytest.fail(
            "Parquet rows must not be loaded without timestamp statistics"
        )

    monkeypatch.setattr(pd, "read_parquet", reject_read)
    with pytest.raises(ValueError, match="timestamp statistics"):
        load_snapshot(
            snapshot,
            manifest_path,
            DataWindow("prototype", date(2017, 8, 20)),
            start=date(2017, 8, 17),
            end=date(2017, 8, 20),
        )


def test_concurrent_snapshot_writes_preserve_both_manifest_entries(
    tmp_path, monkeypatch
) -> None:
    """Concurrent writers queue on the lock, so no manifest entry is lost.

    The first writer is held inside its manifest update while the second is
    shown to be waiting. Without the lock, the second would read the stale
    manifest and overwrite the first one's entry.
    """
    first_at_update = Event()
    release_first = Event()
    second_at_lock = Event()
    # Thread-local, because the patched hooks run in the worker threads and
    # need to know which writer is calling them.
    writer = local()
    data = _sample_data()
    # Captured before patching, so the held writer can still do the real write.
    atomic_write = snapshot_module._atomic_json_write

    class ObservedFileLock(FileLock):
        """FileLock that signals when the second writer contends for it.

        Waiting on the signal avoids guessing, with sleeps, when the second
        writer has reached the lock.
        """

        def acquire(self, *args, **kwargs):
            """Signal that revision 3 wants the lock, then acquire normally."""
            if getattr(writer, "revision", None) == 3:
                second_at_lock.set()
            return super().acquire(*args, **kwargs)

    def pause_first_update(path, value):
        """Hold revision 2 inside its manifest update, then let it finish."""
        if writer.revision == 2:
            first_at_update.set()
            # Bounded, so a bug cannot hang the suite.
            if not release_first.wait(timeout=30):
                raise TimeoutError("first writer was not released")
        atomic_write(path, value)

    def write(revision):
        """Write a snapshot as the given revision from a worker thread."""
        writer.revision = revision
        return write_snapshot(
            data, tmp_path, date(2026, 11, 13), revision=revision
        )

    # Both names are patched on the snapshot module, where they are looked up:
    # it imported FileLock into its own namespace.
    monkeypatch.setattr(snapshot_module, "FileLock", ObservedFileLock)
    monkeypatch.setattr(
        snapshot_module, "_atomic_json_write", pause_first_update
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(write, 2)
        try:
            assert first_at_update.wait(timeout=10)
            second = pool.submit(write, 3)
            assert second_at_lock.wait(timeout=10)
            # Half a second is enough to show that the second writer is
            # blocked. The first is released in finally, so a failure
            # cannot leave the threads hanging.
            with pytest.raises(TimeoutError):
                second.result(timeout=0.5)
        finally:
            release_first.set()
        paths = {first.result(timeout=30).name, second.result(timeout=30).name}

    manifest = json.loads(
        (tmp_path / "snapshot_manifest.json").read_text(encoding="utf-8")
    )
    assert {entry["file"] for entry in manifest["snapshots"]} == paths


def test_snapshot_manifest_entry_describes_the_file(tmp_path) -> None:
    """The manifest entry records exactly the fields the loader relies on.

    These are the file name, source, timeframe, symbols, date range, per-coin
    row counts and SHA-256. A drift in any name or format would break the
    verification of every frozen snapshot.
    """
    snapshot = write_snapshot(_sample_data(), tmp_path, date(2026, 11, 13))

    manifest = json.loads(
        (tmp_path / MANIFEST_NAME).read_text(encoding="utf-8")
    )

    assert manifest == {
        "snapshots": [
            {
                "file": snapshot.name,
                "exchange": "binance",
                "timeframe": "1d",
                "symbols": ["BTC/USDT", "ETH/USDT"],
                # end is the last bar's date, inclusive, unlike the
                # half-open intervals used elsewhere.
                "date_range": {"start": "2017-08-17", "end": "2017-08-19"},
                "row_counts": {"BTC/USDT": 3, "ETH/USDT": 3},
                "sha256": sha256_file(snapshot),
            }
        ]
    }


@pytest.mark.parametrize("revision", [0, 1, True, 2.0, "2"])
def test_snapshot_revision_must_be_an_integer_of_at_least_two(
    tmp_path, revision
) -> None:
    """Only an int revision of at least two is accepted.

    The parameter axis is the bad revision: below the minimum (one is the
    unnumbered original), a bool, a float and a string. The revision
    becomes part of a frozen file name, so True must not turn into
    _True, and a refused revision writes nothing.
    """
    with pytest.raises(ValueError, match="at least 2"):
        write_snapshot(
            _sample_data(), tmp_path, date(2026, 11, 13), revision=revision
        )

    assert not list(tmp_path.iterdir())


def test_invalid_data_is_rejected_before_anything_is_written(
    tmp_path,
) -> None:
    """Invalid data is rejected before any directory, file or manifest exists.

    A failed write must leave no half-made snapshot to trip over later.
    """
    data = _sample_data()
    data = data[data["timestamp"] != pd.Timestamp("2017-08-18", tz="UTC")]
    # A directory that does not exist yet, so creating it would be visible.
    directory = tmp_path / "snapshots"

    with pytest.raises(ValueError, match="missing daily bars"):
        write_snapshot(data, directory, date(2026, 11, 13))

    assert not directory.exists()


@pytest.mark.parametrize("orphan", ["file", "manifest entry"])
def test_snapshot_name_is_not_reused_after_an_interrupted_or_deleted_write(
    tmp_path, orphan
) -> None:
    """A snapshot name is never reused while its file or entry survives.

    The parameter axis is which half is left over. Reusing the name could
    overwrite frozen data, or leave a manifest hash that no longer describes
    the file.
    """
    data = _sample_data()
    first = write_snapshot(data, tmp_path, date(2026, 11, 13))
    manifest_path = tmp_path / MANIFEST_NAME
    if orphan == "file":
        # A file without an entry, as an interrupted run would leave.
        manifest_path.unlink()
        before = first.read_bytes()
    else:
        # An entry without a file, as a deleted snapshot would leave.
        first.unlink()

    with pytest.raises(FileExistsError, match="already exists"):
        write_snapshot(data, tmp_path, date(2026, 11, 13))

    if orphan == "file":
        assert first.read_bytes() == before
    else:
        assert not first.exists()


@pytest.mark.parametrize(
    "contents", ["[]", "{}", '{"snapshots": {}}', '{"snapshots": "none"}']
)
def test_invalid_manifest_is_never_replaced_or_trusted(
    tmp_path, contents
) -> None:
    """A malformed manifest stops the writer and the loader and is kept.

    The parameter axis is the kind of malformation (wrong top-level type,
    missing snapshots and a snapshots value that is not a list).
    Overwriting it would destroy the hashes of earlier frozen snapshots.
    """
    manifest_path = tmp_path / MANIFEST_NAME
    manifest_path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="invalid snapshot manifest"):
        write_snapshot(_sample_data(), tmp_path, date(2026, 11, 13))
    # The snapshot file does not exist: the manifest is read first, so the
    # invalid manifest, not a missing file, must be what is reported.
    with pytest.raises(ValueError, match="invalid snapshot manifest"):
        load_snapshot(
            tmp_path / "binance_1d_20261113.parquet",
            manifest_path,
            DataWindow("prototype", date(2017, 8, 20)),
            start=date(2017, 8, 17),
            end=date(2017, 8, 20),
        )

    assert manifest_path.read_text(encoding="utf-8") == contents
    assert _files_besides_lock(tmp_path) == {MANIFEST_NAME}


@pytest.mark.parametrize("manifest", [None, {"snapshots": []}])
def test_snapshot_must_be_recorded_in_the_manifest(tmp_path, manifest) -> None:
    """A snapshot file with no manifest entry is refused.

    The parameter axis is how the entry is missing: no manifest file at all,
    or one that lists nothing. With no recorded hash the file cannot be
    verified, so it may not be the frozen data (an interrupted write, say).
    """
    snapshot = write_snapshot(_sample_data(), tmp_path, date(2026, 11, 13))
    manifest_path = tmp_path / MANIFEST_NAME
    if manifest is None:
        manifest_path.unlink()
    else:
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="not recorded in the manifest"):
        load_snapshot(
            snapshot,
            manifest_path,
            DataWindow("prototype", date(2017, 8, 20)),
            start=date(2017, 8, 17),
            end=date(2017, 8, 20),
        )


@pytest.mark.parametrize(
    ("start", "end", "error", "message"),
    [
        (datetime(2017, 8, 17), date(2017, 8, 20), TypeError, "dates"),
        (date(2017, 8, 17), "2017-08-20", TypeError, "dates"),
        (date(2017, 8, 20), date(2017, 8, 20), ValueError, "earlier"),
        (date(2017, 8, 21), date(2017, 8, 20), ValueError, "earlier"),
        (date(2017, 8, 17), date(2017, 8, 21), ValueError, "test boundary"),
    ],
)
def test_load_snapshot_checks_the_interval_before_any_file(
    tmp_path, start, end, error, message
) -> None:
    """A bad or test-block interval is refused before any file is opened.

    The parameter axis is the defect: a datetime or string boundary, an
    empty or reversed interval, and a last day on the test start of the
    20th. Neither the snapshot nor the manifest exists here, so reaching
    either would raise a different error.
    """
    with pytest.raises(error, match=message):
        load_snapshot(
            tmp_path / "missing.parquet",
            tmp_path / MANIFEST_NAME,
            DataWindow("prototype", date(2017, 8, 20)),
            start=start,
            end=end,
        )


def _write_table(**columns) -> Callable[[Path], None]:
    """Build a writer that saves the given columns as a bare Parquet table."""
    return lambda path: pq.write_table(pa.table(columns), path)


def _write_without_row_groups(path: Path) -> None:
    """Write a Parquet file with a timestamp column but no row groups.

    Opening a ParquetWriter and writing nothing leaves a valid file whose
    footer has no statistics to read.
    """
    with pq.ParquetWriter(path, pa.schema([("timestamp", UTC_TIMESTAMP)])):
        pass


# An arbitrary valid UTC instant: the first day of the prototype window.
_DAY = datetime(2017, 8, 17, tzinfo=UTC)


@pytest.mark.parametrize(
    ("write", "message"),
    [
        (_write_table(close=[1.0]), "one timestamp column"),
        (
            _write_table(timestamp=pa.array([_DAY], pa.timestamp("ns"))),
            "timestamps must use UTC",
        ),
        (
            _write_table(
                timestamp=pa.array([_DAY], pa.timestamp("ns", "Asia/Shanghai"))
            ),
            "timestamps must use UTC",
        ),
        (
            _write_table(timestamp=["2017-08-17"]),
            "timestamps must use UTC",
        ),
        (_write_without_row_groups, "no row groups"),
        # A null timestamp is a row the guard cannot date, so statistics
        # with any null are refused even though a minimum and maximum exist.
        (
            _write_table(timestamp=pa.array([_DAY, None], UTC_TIMESTAMP)),
            "timestamp statistics",
        ),
        (
            _write_table(timestamp=pa.array([None, None], UTC_TIMESTAMP)),
            "timestamp statistics",
        ),
    ],
    ids=[
        "no-timestamp",
        "naive",
        "other-zone",
        "text",
        "no-row-groups",
        "null-timestamp",
        "all-null",
    ],
)
def test_snapshot_rejects_unusable_parquet_footers(
    tmp_path, write, message
) -> None:
    """A file whose footer cannot give trustworthy UTC date bounds is refused.

    The parameter axis is the defect: no timestamp column, a naive, foreign
    zone or text timestamp, no row groups, and null timestamps. The manifest
    hash matches, so only the footer checks can fire, and the guard relies
    on the footer before any row is read.
    """
    snapshot, manifest_path = _register_parquet(tmp_path, write)

    with pytest.raises(ValueError, match=message):
        load_snapshot(
            snapshot,
            manifest_path,
            DataWindow("prototype", date(2017, 8, 20)),
            start=date(2017, 8, 17),
            end=date(2017, 8, 18),
        )


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda entry: entry["row_counts"].update({"BTC/USDT": 99}),
            "row counts do not match manifest",
        ),
        (
            lambda entry: entry["date_range"].update({"start": "2017-08-18"}),
            "date range does not match manifest",
        ),
        (
            lambda entry: entry["date_range"].update({"end": "2017-08-18"}),
            "date range does not match manifest",
        ),
    ],
    ids=["row-counts", "range-start", "range-end"],
)
def test_snapshot_rows_and_footer_must_match_the_manifest(
    tmp_path, edit, message
) -> None:
    """The manifest's row counts and date range must describe the file.

    The parameter axis is the manifest field that is falsified. A mismatch
    means the manifest is not describing this data, so it cannot be trusted.
    """
    snapshot = write_snapshot(_sample_data(), tmp_path, date(2026, 11, 13))
    manifest_path = tmp_path / MANIFEST_NAME
    # The Parquet file is untouched, so its hash still matches.
    _edit_manifest(manifest_path, edit)

    with pytest.raises(ValueError, match=message):
        load_snapshot(
            snapshot,
            manifest_path,
            DataWindow("prototype", date(2017, 8, 20)),
            start=date(2017, 8, 17),
            end=date(2017, 8, 20),
        )


def test_loaded_rows_are_checked_against_the_footer_and_the_guard(
    tmp_path,
) -> None:
    """Loaded rows are re-checked, so the footer is a shortcut, not a trust.

    Rows must match the footer range, and rows inside the test block are
    refused by the guard even when the footer agrees with them.
    """
    data = _sample_data()
    entry = {"row_counts": {"BTC/USDT": 3, "ETH/USDT": 3}}
    footer = {"start": "2017-08-17", "end": "2017-08-19"}
    path = tmp_path / "x.parquet"
    allowed = DataWindow("prototype", date(2017, 8, 20))

    snapshot_module._validate_loaded_snapshot(
        data, entry, path, footer, allowed
    )
    with pytest.raises(ValueError, match="date range does not match"):
        snapshot_module._validate_loaded_snapshot(
            data, entry, path, {**footer, "end": "2017-08-18"}, allowed
        )
    # A footer that understates the rows cannot hide a test-block row.
    with pytest.raises(ValueError, match="test boundary"):
        snapshot_module._validate_loaded_snapshot(
            data,
            entry,
            path,
            footer,
            DataWindow("prototype", date(2017, 8, 19)),
        )


@pytest.mark.parametrize("failing_step", ["hash", "manifest"])
def test_failed_snapshot_write_leaves_no_file_and_keeps_the_manifest(
    tmp_path, monkeypatch, failing_step
) -> None:
    """A write that fails part-way leaves no new file and the same manifest.

    The parameter axis is the step that raises OSError. A crash must not
    leave an unrecorded snapshot or a manifest entry without a file.
    """
    data = _sample_data()
    first = write_snapshot(data, tmp_path, date(2026, 11, 13))
    manifest_path = tmp_path / MANIFEST_NAME
    manifest_before = manifest_path.read_bytes()

    def fail(*args, **kwargs):
        """Simulate a full disk."""
        raise OSError("disk full")

    # "hash" fails before the file is in place, "manifest" after it is.
    # The functions are patched on the snapshot module, where the writer
    # looks them up.
    target = "sha256_file" if failing_step == "hash" else "_atomic_json_write"
    monkeypatch.setattr(snapshot_module, target, fail)

    # Revision 2, because the first write already took the unnumbered name.
    with pytest.raises(OSError, match="disk full"):
        write_snapshot(data, tmp_path, date(2026, 11, 13), revision=2)

    assert manifest_path.read_bytes() == manifest_before
    assert _files_besides_lock(tmp_path) == {first.name, MANIFEST_NAME}


def test_failed_manifest_write_keeps_the_previous_manifest(tmp_path) -> None:
    """An error while serialising leaves the old manifest and no temp file.

    The manifest is written to a temporary file and renamed into place, so a
    failure can never leave a truncated manifest that hides frozen hashes.
    """
    manifest_path = tmp_path / MANIFEST_NAME
    manifest_path.write_text('{"snapshots": []}', encoding="utf-8")

    # object() is not JSON serialisable, so the dump fails part-way.
    with pytest.raises(TypeError):
        snapshot_module._atomic_json_write(manifest_path, {"bad": object()})

    assert manifest_path.read_text(encoding="utf-8") == '{"snapshots": []}'
    assert _files_besides_lock(tmp_path) == {MANIFEST_NAME}


def test_sha256_file_hashes_files_larger_than_one_chunk(tmp_path) -> None:
    """Chunked hashing gives the digest of the whole content.

    The hash is the integrity check on frozen data, so a chunk-boundary bug
    would corrupt every verification.
    """
    # About 2.4 MB, more than two of the 1 MiB read chunks.
    content = b"frozen" * 400_000
    path = tmp_path / "large.bin"
    path.write_bytes(content)

    assert sha256_file(path) == hashlib.sha256(content).hexdigest()


def test_committed_snapshot_files_match_manifest() -> None:
    """Every committed snapshot matches its hash and the newest still loads.

    This catches a frozen file or manifest edited outside the writer. It
    reads the committed data itself, not a synthetic copy.
    """
    root = Path(__file__).resolve().parents[1]
    directory = root / "data" / "snapshots"
    manifest_path = directory / "snapshot_manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))[
        "snapshots"
    ]
    assert entries
    for entry in entries:
        assert sha256_file(directory / entry["file"]) == entry["sha256"]
    config = load_config(root / "configs" / "proto.yaml")
    # The last entry is the newest revision, the one configs should pin.
    load_snapshot(
        directory / entries[-1]["file"],
        manifest_path,
        DataWindow(config.phase, config.window.test_start),
        start=config.window.data_start,
        end=config.window.validation_end,
    )
