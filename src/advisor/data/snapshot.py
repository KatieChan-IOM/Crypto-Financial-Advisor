"""Immutable Parquet snapshots and integrity-checked snapshot loading."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv
from advisor.data.window import DataWindow

MANIFEST_NAME = "snapshot_manifest.json"


def sha256_file(path: str | Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(path: Path) -> dict[str, Any]:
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


def write_snapshot(
    data: pd.DataFrame,
    snapshot_dir: str | Path,
    snapshot_date: date,
    *,
    revision: int | None = None,
) -> Path:
    """Write a dated snapshot once and append its metadata to the manifest."""
    if revision is not None and (type(revision) is not int or revision < 2):
        raise ValueError("snapshot revision must be an integer of at least 2")
    validate_ohlcv(data)
    directory = Path(snapshot_dir)
    directory.mkdir(parents=True, exist_ok=True)
    suffix = f"_{revision}" if revision is not None else ""
    filename = f"binance_1d_{snapshot_date:%Y%m%d}{suffix}.parquet"
    target = directory / filename
    manifest_path = directory / MANIFEST_NAME
    manifest = _read_manifest(manifest_path)
    if target.exists() or any(
        entry.get("file") == filename for entry in manifest["snapshots"]
    ):
        raise FileExistsError(f"snapshot already exists: {target}")

    handle, temporary_name = tempfile.mkstemp(
        dir=directory, prefix=f".{filename}.", suffix=".parquet"
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    target_written = False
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
) -> pd.DataFrame:
    """Load a frozen snapshot after verifying its manifest hash and date guard."""
    snapshot = Path(snapshot_path)
    manifest = _read_manifest(Path(manifest_path))
    entry = next(
        (
            item
            for item in manifest["snapshots"]
            if item.get("file") == snapshot.name
        ),
        None,
    )
    if entry is None:
        raise ValueError(f"snapshot is not recorded in the manifest: {snapshot.name}")
    actual_hash = sha256_file(snapshot)
    if actual_hash != entry.get("sha256"):
        raise ValueError(f"snapshot SHA-256 does not match manifest: {snapshot}")

    data = pd.read_parquet(snapshot)
    validate_ohlcv(data)
    expected_counts = {
        symbol: int((data["symbol"] == symbol).sum()) for symbol in MARKET_SYMBOLS
    }
    if entry.get("row_counts") != expected_counts:
        raise ValueError(f"snapshot row counts do not match manifest: {snapshot}")
    expected_range = {
        "start": data["timestamp"].min().date().isoformat(),
        "end": data["timestamp"].max().date().isoformat(),
    }
    if entry.get("date_range") != expected_range:
        raise ValueError(f"snapshot date range does not match manifest: {snapshot}")
    window.ensure_allowed(data["timestamp"].tolist())
    return data
