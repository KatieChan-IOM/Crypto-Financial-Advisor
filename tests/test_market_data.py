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

UTC_TIMESTAMP = pa.timestamp("ns", tz="UTC")


def _sample_data(days: int = 3) -> pd.DataFrame:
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
    """A candle that opens on ``2017-08-<day>`` at 00:00 UTC."""
    opened = datetime(2017, 8, day, tzinfo=UTC)
    return [int(opened.timestamp() * 1000), 10, 12, 9, 11, 1]


class FakeExchange:
    def __init__(self, candles):
        self.candles = candles
        self.calls = []
        self.markets = {"BTC/USDT": {}, "ETH/USDT": {}}

    def load_markets(self):
        return self.markets

    def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
        self.calls.append((symbol, timeframe, since, limit, params))
        return [
            candle
            for candle in self.candles
            if since <= candle[0] <= params["until"]
        ][: min(2, limit)]


class ScriptedExchange:
    """Returns the given pages in turn, ignoring ``since`` and ``until``."""

    def __init__(self, pages):
        self.pages = list(pages)
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
        self.calls += 1
        return self.pages.pop(0) if self.pages else []


class FlakyOnceExchange(FakeExchange):
    def __init__(self, candles):
        super().__init__(candles)
        self.failures = 1

    def fetch_ohlcv(self, symbol, timeframe, since, limit, params):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("temporary network failure")
        return super().fetch_ohlcv(symbol, timeframe, since, limit, params)


def _install_ccxt(monkeypatch, exchange) -> None:
    monkeypatch.setitem(
        sys.modules,
        "ccxt",
        SimpleNamespace(
            binance=lambda settings: exchange, NetworkError=ConnectionError
        ),
    )


def _forbid_ccxt_exchange(monkeypatch) -> None:
    def binance(settings):
        pytest.fail("a refused request must not reach the exchange")

    monkeypatch.setitem(
        sys.modules,
        "ccxt",
        SimpleNamespace(binance=binance, NetworkError=ConnectionError),
    )


def _register_parquet(
    directory: Path, write: Callable[[Path], None]
) -> tuple[Path, Path]:
    """Write a raw Parquet file and a manifest entry carrying its hash."""
    snapshot = directory / "raw.parquet"
    write(snapshot)
    manifest_path = directory / MANIFEST_NAME
    entry = {"file": snapshot.name, "sha256": sha256_file(snapshot)}
    manifest_path.write_text(
        json.dumps({"snapshots": [entry]}), encoding="utf-8"
    )
    return snapshot, manifest_path


def _edit_manifest(manifest_path: Path, edit: Callable[[dict], None]) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    edit(manifest["snapshots"][0])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _files_besides_lock(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()} - {LOCK_NAME}


def test_fetch_symbol_paginates_and_excludes_end_date() -> None:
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
    assert all(
        call[4] == {"until": timestamps[3] - 1} for call in exchange.calls
    )


def test_fetch_symbol_rejects_truncated_history() -> None:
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
    start = date(2017, 8, 17)
    end = date(2017, 8, 20)
    timestamps = [
        int(datetime(2017, 8, day, tzinfo=UTC).timestamp() * 1000)
        for day in range(17, 21)
    ]
    candles = [[timestamp, 10, 12, 9, 11, 1] for timestamp in timestamps]
    exchange = FakeExchange(candles)
    options = []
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
        # Stale candles from before ``since`` are not usable.
        ([[_candle(10), _candle(11)]], "returned no daily candles"),
        ([[_candle(18), _candle(19)]], "does not start on 2017-08-17"),
        # The second page holds only the (excluded) end day.
        ([[_candle(17), _candle(18)], [_candle(20)]], "end on 2017-08-19"),
    ],
    ids=["empty", "stale", "late-start", "early-stop"],
)
def test_fetch_symbol_rejects_incomplete_history(pages, message) -> None:
    with pytest.raises(ValueError, match=message):
        _fetch_symbol(
            ScriptedExchange(pages),
            "BTC/USDT",
            date(2017, 8, 17),
            date(2017, 8, 20),
            DataWindow("prototype", date(2017, 8, 20)),
        )


def test_fetch_symbol_drops_candles_outside_the_interval() -> None:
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
    assert exchange.calls == 1


def test_fetch_symbol_stops_before_requesting_a_test_block_page() -> None:
    exchange = FakeExchange([_candle(day) for day in range(17, 21)])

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
    _forbid_ccxt_exchange(monkeypatch)

    with pytest.raises(error, match=message):
        fetch_binance_ohlcv(
            start, end, DataWindow("prototype", date(2017, 8, 20))
        )


def test_fetch_binance_rejects_a_coin_that_is_not_listed(monkeypatch) -> None:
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
    exchange = FlakyOnceExchange([_candle(day) for day in range(17, 20)])
    _install_ccxt(monkeypatch, exchange)
    # The pause is read at call time, so no real second is spent waiting.
    monkeypatch.setattr(fetch_module, "BACKOFF_SECONDS", 0.0)

    data = fetch_binance_ohlcv(
        date(2017, 8, 17),
        date(2017, 8, 20),
        DataWindow("prototype", date(2017, 8, 20)),
    )

    assert len(data) == 6
    assert exchange.failures == 0


def test_snapshot_revision_preserves_original(tmp_path) -> None:
    data = _sample_data()
    original = write_snapshot(data, tmp_path, date(2026, 11, 13))
    original_bytes = original.read_bytes()
    revised = write_snapshot(data, tmp_path, date(2026, 11, 13), revision=2)

    assert revised.name == "binance_1d_20261113_2.parquet"
    assert original.read_bytes() == original_bytes
    with pytest.raises(FileExistsError, match="already exists"):
        write_snapshot(data, tmp_path, date(2026, 11, 13), revision=2)
    with pytest.raises(ValueError, match="revision"):
        write_snapshot(data, tmp_path, date(2026, 11, 13), revision=1)


def test_snapshot_is_hash_verified_and_guarded(tmp_path) -> None:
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

    with pytest.raises(ValueError, match="test boundary"):
        load_snapshot(
            snapshot,
            manifest_path,
            DataWindow("prototype", date(2017, 8, 19)),
            start=date(2017, 8, 17),
            end=date(2017, 8, 19),
        )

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
    snapshot = write_snapshot(_sample_data(), tmp_path, date(2026, 11, 13))
    manifest_path = tmp_path / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["snapshots"][0]["date_range"]["end"] = "2017-08-18"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def reject_read(*args, **kwargs):
        pytest.fail("Parquet rows must not be loaded before the guard")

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
    snapshot = write_snapshot(_sample_data(), tmp_path, date(2026, 11, 13))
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
    data = _sample_data()
    snapshot = write_snapshot(data, tmp_path, date(2026, 11, 13))
    data.to_parquet(snapshot, index=False, write_statistics=False)
    manifest_path = tmp_path / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["snapshots"][0]["sha256"] = sha256_file(snapshot)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def reject_read(*args, **kwargs):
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
    first_at_update = Event()
    release_first = Event()
    second_at_lock = Event()
    writer = local()
    data = _sample_data()
    atomic_write = snapshot_module._atomic_json_write

    class ObservedFileLock(FileLock):
        def acquire(self, *args, **kwargs):
            if getattr(writer, "revision", None) == 3:
                second_at_lock.set()
            return super().acquire(*args, **kwargs)

    def pause_first_update(path, value):
        if writer.revision == 2:
            first_at_update.set()
            if not release_first.wait(timeout=30):
                raise TimeoutError("first writer was not released")
        atomic_write(path, value)

    def write(revision):
        writer.revision = revision
        return write_snapshot(
            data, tmp_path, date(2026, 11, 13), revision=revision
        )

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
    with pytest.raises(ValueError, match="at least 2"):
        write_snapshot(
            _sample_data(), tmp_path, date(2026, 11, 13), revision=revision
        )

    assert not list(tmp_path.iterdir())


def test_invalid_data_is_rejected_before_anything_is_written(
    tmp_path,
) -> None:
    data = _sample_data()
    data = data[data["timestamp"] != pd.Timestamp("2017-08-18", tz="UTC")]
    directory = tmp_path / "snapshots"

    with pytest.raises(ValueError, match="missing daily bars"):
        write_snapshot(data, directory, date(2026, 11, 13))

    assert not directory.exists()


@pytest.mark.parametrize("orphan", ["file", "manifest entry"])
def test_snapshot_name_is_not_reused_after_an_interrupted_or_deleted_write(
    tmp_path, orphan
) -> None:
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
    manifest_path = tmp_path / MANIFEST_NAME
    manifest_path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="invalid snapshot manifest"):
        write_snapshot(_sample_data(), tmp_path, date(2026, 11, 13))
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
    with pytest.raises(error, match=message):
        load_snapshot(
            tmp_path / "missing.parquet",
            tmp_path / MANIFEST_NAME,
            DataWindow("prototype", date(2017, 8, 20)),
            start=start,
            end=end,
        )


def _write_table(**columns) -> Callable[[Path], None]:
    return lambda path: pq.write_table(pa.table(columns), path)


def _write_without_row_groups(path: Path) -> None:
    with pq.ParquetWriter(path, pa.schema([("timestamp", UTC_TIMESTAMP)])):
        pass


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
    data = _sample_data()
    first = write_snapshot(data, tmp_path, date(2026, 11, 13))
    manifest_path = tmp_path / MANIFEST_NAME
    manifest_before = manifest_path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    # "hash" fails before the file is in place, "manifest" after it is.
    target = "sha256_file" if failing_step == "hash" else "_atomic_json_write"
    monkeypatch.setattr(snapshot_module, target, fail)

    with pytest.raises(OSError, match="disk full"):
        write_snapshot(data, tmp_path, date(2026, 11, 13), revision=2)

    assert manifest_path.read_bytes() == manifest_before
    assert _files_besides_lock(tmp_path) == {first.name, MANIFEST_NAME}


def test_failed_manifest_write_keeps_the_previous_manifest(tmp_path) -> None:
    manifest_path = tmp_path / MANIFEST_NAME
    manifest_path.write_text('{"snapshots": []}', encoding="utf-8")

    with pytest.raises(TypeError):
        snapshot_module._atomic_json_write(manifest_path, {"bad": object()})

    assert manifest_path.read_text(encoding="utf-8") == '{"snapshots": []}'
    assert _files_besides_lock(tmp_path) == {MANIFEST_NAME}


def test_sha256_file_hashes_files_larger_than_one_chunk(tmp_path) -> None:
    content = b"frozen" * 400_000
    path = tmp_path / "large.bin"
    path.write_bytes(content)

    assert sha256_file(path) == hashlib.sha256(content).hexdigest()


def test_committed_snapshot_files_match_manifest() -> None:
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
    load_snapshot(
        directory / entries[-1]["file"],
        manifest_path,
        DataWindow(config.phase, config.window.test_start),
        start=config.window.data_start,
        end=config.window.validation_end,
    )
