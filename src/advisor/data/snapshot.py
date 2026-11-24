"""Immutable Parquet snapshots and integrity-checked snapshot loading.

A snapshot is a write-once Parquet file of validated daily candles, recorded
in ``snapshot_manifest.json`` next to it. Each manifest entry holds the
file's SHA-256, its first and last UTC date and the row count per coin.
Experiments read only listed snapshots: the loader checks the hash, the
Parquet footer and the rows against the entry, and asks the ``DataWindow``
guard about the date range before any row is read.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from advisor.config import ExperimentConfig
from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv
from advisor.data.window import DataWindow

MANIFEST_NAME = "snapshot_manifest.json"
LOCK_NAME = ".snapshot_manifest.lock"


def sha256_file(path: str | Path) -> str:
    """Return a file's SHA-256 digest as lowercase hex.

    The file is read in 1 MiB chunks, so large files are not held in memory.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(path: Path) -> dict[str, Any]:
    """Return the parsed manifest, or an empty one if the file is absent.

    Raises:
        ValueError: If the file is not a JSON object with a ``snapshots``
            list. The entries themselves are not checked here.
    """
    if not path.exists():
        return {"snapshots": []}
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("snapshots"), list
    ):
        raise ValueError(f"invalid snapshot manifest: {path}")
    return manifest


def _atomic_json_write(path: Path, value: dict[str, Any]) -> None:
    """Write ``value`` to ``path`` as JSON so readers never see a partial file.

    The text goes to a temporary file in the same directory and is moved into
    place with ``os.replace``, which is atomic only within one filesystem.
    The temporary file is removed if anything fails.
    """
    handle, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _manifest_entry(snapshot: Path, manifest_path: Path) -> dict[str, Any]:
    """Return the manifest entry for ``snapshot``, matched by file name.

    Raises:
        ValueError: If the snapshot is not recorded. A file without an entry
            has no hash to verify against, so it must not be used.
    """
    manifest = _read_manifest(manifest_path)
    entry = next(
        (
            item
            for item in manifest["snapshots"]
            if item.get("file") == snapshot.name
        ),
        None,
    )
    if entry is None:
        raise ValueError(
            f"snapshot is not recorded in the manifest: {snapshot.name}"
        )
    return entry


def _verified_parquet_range(
    snapshot: Path, window: DataWindow
) -> tuple[date, date]:
    """Return the first and last UTC date in a snapshot, from its footer.

    Only the Parquet metadata is read, never the rows. The ``timestamp``
    column must be UTC and every row group must carry complete min/max
    statistics with no nulls, so that they are exact bounds. ``window``
    refuses a range that reaches into the test block.

    Raises:
        ValueError: If the timestamp column or its statistics are unusable,
            or ``window`` refuses the range.
    """
    parquet = pq.ParquetFile(snapshot)
    timestamp_index = parquet.schema_arrow.get_field_index("timestamp")
    if timestamp_index < 0:
        raise ValueError(
            f"snapshot must have one timestamp column: {snapshot}"
        )
    timestamp_type = parquet.schema_arrow.field(timestamp_index).type
    if not pa.types.is_timestamp(timestamp_type) or timestamp_type.tz != "UTC":
        raise ValueError(f"snapshot timestamps must use UTC: {snapshot}")
    if parquet.metadata.num_row_groups == 0:
        raise ValueError(f"snapshot has no row groups: {snapshot}")

    # Statistics are indexed by physical (leaf) column, which differs from
    # the schema position when any column is nested, so look it up by path.
    physical_indices = [
        index
        for index in range(parquet.metadata.num_columns)
        if parquet.metadata.row_group(0).column(index).path_in_schema
        == "timestamp"
    ]
    if len(physical_indices) != 1:
        raise ValueError(
            f"snapshot must have one timestamp column: {snapshot}"
        )
    physical_index = physical_indices[0]
    bounds = []
    for index in range(parquet.metadata.num_row_groups):
        column = parquet.metadata.row_group(index).column(physical_index)
        stats = column.statistics
        if stats is None or not stats.has_min_max or stats.null_count != 0:
            raise ValueError(
                f"snapshot needs complete timestamp statistics: {snapshot}"
            )
        # Guarding the footer bounds means a snapshot that reaches into the
        # test block is refused before any of its rows are read.
        window.ensure_allowed([stats.min, stats.max])
        bounds.append((stats.min.date(), stats.max.date()))
    return min(bound[0] for bound in bounds), max(bound[1] for bound in bounds)


def _validate_loaded_snapshot(
    data: pd.DataFrame,
    entry: dict[str, Any],
    snapshot: Path,
    expected_range: dict[str, str],
    window: DataWindow,
) -> None:
    """Check the loaded rows against the manifest entry and the guard.

    The footer statistics are only a pre-read shortcut; the rows are
    authoritative. They must pass ``validate_ohlcv``, match the recorded
    per-coin row counts and span exactly ``expected_range`` (the footer
    range as ISO dates), and each timestamp must pass ``window``.
    """
    validate_ohlcv(data)
    expected_counts = {
        symbol: int((data["symbol"] == symbol).sum())
        for symbol in MARKET_SYMBOLS
    }
    if entry.get("row_counts") != expected_counts:
        raise ValueError(
            f"snapshot row counts do not match manifest: {snapshot}"
        )
    actual_range = {
        "start": data["timestamp"].min().date().isoformat(),
        "end": data["timestamp"].max().date().isoformat(),
    }
    if actual_range != expected_range:
        raise ValueError(
            f"snapshot date range does not match manifest: {snapshot}"
        )
    # Do not trust the footer to describe the rows: the guard also sees every
    # timestamp that is actually in memory.
    window.ensure_allowed(data["timestamp"].tolist())


def write_snapshot(
    data: pd.DataFrame,
    snapshot_dir: str | Path,
    snapshot_date: date,
    *,
    revision: int | None = None,
) -> Path:
    """Write a dated snapshot once and append its metadata to the manifest.

    The file is ``binance_1d_<YYYYMMDD>[_<revision>].parquet`` in
    ``snapshot_dir`` (created if needed), where ``snapshot_date`` is the day
    the data was fetched. A snapshot is never overwritten: to freeze new
    data on the same day, pass ``revision`` of at least 2, which leaves the
    original untouched so configs pinned to it still verify. ``data`` must
    pass ``validate_ohlcv``. Returns the path of the new file.

    Raises:
        ValueError: If ``revision`` is not an ``int`` of at least 2, the data
            is invalid or the existing manifest is malformed.
        FileExistsError: If the file or a manifest entry of that name exists.
    """
    if revision is not None and (type(revision) is not int or revision < 2):
        raise ValueError("snapshot revision must be an integer of at least 2")
    validate_ohlcv(data)
    directory = Path(snapshot_dir)
    directory.mkdir(parents=True, exist_ok=True)
    suffix = f"_{revision}" if revision is not None else ""
    filename = f"binance_1d_{snapshot_date:%Y%m%d}{suffix}.parquet"
    target = directory / filename
    manifest_path = directory / MANIFEST_NAME
    # Keep read and update together so concurrent writers cannot lose entries.
    with FileLock(directory / LOCK_NAME, timeout=30):
        manifest = _read_manifest(manifest_path)
        # Either alone is a conflict: a file without an entry (an
        # interrupted run) or an entry without a file (a deleted snapshot)
        # must not be reused under the same name.
        if target.exists() or any(
            entry.get("file") == filename for entry in manifest["snapshots"]
        ):
            raise FileExistsError(f"snapshot already exists: {target}")

        # Build the file under a temporary name and move it into place, so a
        # crash never leaves a partial file under the real name.
        handle, temporary_name = tempfile.mkstemp(
            dir=directory, prefix=f".{filename}.", suffix=".parquet"
        )
        os.close(handle)
        temporary_path = Path(temporary_name)
        target_written = False
        # The file is in place before the manifest entry, so if recording
        # fails it is removed again and no unrecorded snapshot is left. A
        # crash in between leaves one that the loader refuses (no entry).
        try:
            data.to_parquet(temporary_path, index=False)
            entry = {
                "file": filename,
                "exchange": "binance",
                "timeframe": "1d",
                "symbols": list(MARKET_SYMBOLS),
                "date_range": {
                    "start": data["timestamp"].min().date().isoformat(),
                    "end": data["timestamp"].max().date().isoformat(),
                },
                "row_counts": {
                    symbol: int((data["symbol"] == symbol).sum())
                    for symbol in MARKET_SYMBOLS
                },
                "sha256": sha256_file(temporary_path),
            }
            os.replace(temporary_path, target)
            target_written = True
            manifest["snapshots"].append(entry)
            _atomic_json_write(manifest_path, manifest)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            if target_written:
                target.unlink(missing_ok=True)
            raise
    return target


def load_snapshot(
    snapshot_path: str | Path,
    manifest_path: str | Path,
    window: DataWindow,
    *,
    start: date,
    end: date,
) -> pd.DataFrame:
    """Load a verified snapshot that covers ``[start, end)``.

    The interval specifies required coverage, not a filter: the complete
    snapshot is returned. Callers must select their training or validation
    dates explicitly to avoid mixing data between those windows. The
    interval is half-open in UTC dates, so ``end`` itself is not required.

    The checks run in this order, and the guard-related ones come before any
    row is read: interval types and the ``window`` guard, the manifest entry,
    the file's SHA-256, the Parquet footer (UTC timestamps, complete
    statistics, ``window`` guard on the date range), the footer range
    against the manifest and the requested interval, and finally the rows
    against the manifest.

    Raises:
        TypeError: If ``start`` or ``end`` is not an exact ``date``.
        ValueError: If ``start >= end``, ``window`` refuses the interval or
            the snapshot's dates, the snapshot is not in the manifest, or the
            file, its footer or its rows disagree with the manifest or do
            not cover the interval.
    """
    if type(start) is not date or type(end) is not date:
        raise TypeError("snapshot interval boundaries must be dates")
    if start >= end:
        raise ValueError("snapshot interval start must be earlier than end")
    # Refuse a test-block interval before touching any file.
    window.ensure_allowed(start)
    window.ensure_allowed(end - timedelta(days=1))
    snapshot = Path(snapshot_path)
    entry = _manifest_entry(snapshot, Path(manifest_path))
    # Hashing first means the footer read below describes exactly the file
    # that was frozen, not a replaced or truncated one.
    actual_hash = sha256_file(snapshot)
    if actual_hash != entry.get("sha256"):
        raise ValueError(
            f"snapshot SHA-256 does not match manifest: {snapshot}"
        )

    first, last = _verified_parquet_range(snapshot, window)
    expected_range = {"start": first.isoformat(), "end": last.isoformat()}
    if entry.get("date_range") != expected_range:
        raise ValueError(
            f"snapshot date range does not match manifest: {snapshot}"
        )
    if first > start or last < end - timedelta(days=1):
        raise ValueError(
            f"snapshot does not cover requested interval: {snapshot}"
        )

    # Rows are read only now that the footer range has passed the guard.
    data = pd.read_parquet(snapshot)
    _validate_loaded_snapshot(data, entry, snapshot, expected_range, window)
    return data


def load_configured_snapshot(
    config: ExperimentConfig, snapshot_dir: str | Path
) -> pd.DataFrame:
    """Load the snapshot pinned by ``config.snapshot_file``.

    The data is verified against the manifest in ``snapshot_dir`` and must
    cover ``[window.data_start, window.test_start)``. Because the config hash
    includes the file name, a hash identifies the exact frozen data used. The
    whole snapshot is returned; slice it with ``select_dates``.
    """
    directory = Path(snapshot_dir)
    return load_snapshot(
        directory / config.snapshot_file,
        directory / MANIFEST_NAME,
        DataWindow(config.phase, config.window.test_start),
        start=config.window.data_start,
        end=config.window.test_start,
    )


def select_dates(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Rows with UTC date in ``[start, end)``, with their index labels kept.

    Works on OHLCV data (``timestamp`` column, which takes precedence) and on
    feature frames (``DatetimeIndex``), so each training or validation slice
    is explicit. The timestamps must be timezone-aware; any zone works, as
    the bounds are UTC midnights.

    Raises:
        TypeError: If ``start`` or ``end`` is not an exact ``date``, or the
            timestamps are naive.
        ValueError: If ``start >= end`` or the frame has neither a
            ``timestamp`` column nor a ``DatetimeIndex``.
    """
    if type(start) is not date or type(end) is not date:
        raise TypeError("selection boundaries must be dates")
    if start >= end:
        raise ValueError("selection start must be earlier than end")
    if "timestamp" in frame.columns:
        timestamps = pd.DatetimeIndex(frame["timestamp"])
    elif isinstance(frame.index, pd.DatetimeIndex):
        timestamps = frame.index
    else:
        raise ValueError("frame needs a timestamp column or DatetimeIndex")
    lower = pd.Timestamp(start, tz="UTC")
    upper = pd.Timestamp(end, tz="UTC")
    return frame[(timestamps >= lower) & (timestamps < upper)]
