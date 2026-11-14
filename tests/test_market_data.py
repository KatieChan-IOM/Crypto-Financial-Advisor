import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Event, local
from types import SimpleNamespace

import pandas as pd
import pytest
from filelock import FileLock

import advisor.data.snapshot as snapshot_module
from advisor.config import load_config
from advisor.data.fetch import _fetch_symbol, fetch_binance_ohlcv
from advisor.data.snapshot import load_snapshot, sha256_file, write_snapshot
from advisor.data.validation import validate_ohlcv
from advisor.data.window import DataWindow


def _sample_data(days: int = 3) -> pd.DataFrame:
    timestamps = pd.date_range("2017-08-17", periods=days, freq="D", tz="UTC")
    records = []
    for symbol in ("BTC/USDT", "ETH/USDT"):
        for index, timestamp in enumerate(timestamps):
            records.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "open": 10.0 + index,
                    "high": 12.0 + index,
                    "low": 9.0 + index,
                    "close": 11.0 + index,
                    "volume": 1.0,
                }
            )
    return pd.DataFrame(records)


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


def test_validate_ohlcv_rejects_missing_days() -> None:
    data = _sample_data()
    data = data[data["timestamp"] != pd.Timestamp("2017-08-18", tz="UTC")]

    with pytest.raises(ValueError, match="missing daily bars"):
        validate_ohlcv(data)


def test_validate_ohlcv_requires_utc_midnight_candles() -> None:
    data = _sample_data()
    data["timestamp"] += pd.Timedelta(hours=1)

    with pytest.raises(ValueError, match="UTC midnight"):
        validate_ohlcv(data)


def test_validate_ohlcv_rejects_invalid_prices_and_negative_volume() -> None:
    data = _sample_data()
    data.loc[0, "high"] = 1.0
    with pytest.raises(ValueError, match="high must be at least"):
        validate_ohlcv(data)

    data = _sample_data()
    data.loc[0, "close"] = 0.0
    with pytest.raises(ValueError, match="OHLC prices must be positive"):
        validate_ohlcv(data)

    data = _sample_data()
    data.loc[0, "volume"] = -1.0
    with pytest.raises(ValueError, match="volume must be non-negative"):
        validate_ohlcv(data)


def test_validate_ohlcv_rejects_duplicate_and_unaligned_timestamps() -> None:
    data = _sample_data()
    with pytest.raises(ValueError, match="duplicate timestamps"):
        validate_ohlcv(pd.concat([data, data.iloc[[0]]], ignore_index=True))

    data = _sample_data()
    eth = data["symbol"] == "ETH/USDT"
    data.loc[eth, "timestamp"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="aligned"):
        validate_ohlcv(data)


def test_fetch_symbol_paginates_and_excludes_end_date() -> None:
    start = date(2017, 8, 17)
    end = date(2017, 8, 20)
    timestamps = [
        int(datetime(2017, 8, day, tzinfo=timezone.utc).timestamp() * 1000)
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
        int(datetime(2017, 8, day, tzinfo=timezone.utc).timestamp() * 1000)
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
        int(datetime(2017, 8, day, tzinfo=timezone.utc).timestamp() * 1000)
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
