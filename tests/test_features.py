"""Market features, fold scaler and look-ahead guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advisor.features import FoldScaler, compute_features
from advisor.features.engineering import WARMUP_DAYS, feature_columns

SYMBOLS = ("BTC/USDT", "ETH/USDT")


def _market(days: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2017-08-17", periods=days, freq="D", tz="UTC")
    frames = []
    for symbol in SYMBOLS:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, days)))
        open_ = np.concatenate([[100.0], close[:-1]])
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, days))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, days))
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "symbol": symbol,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": rng.uniform(100, 200, days),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _steady_market(days: int) -> pd.DataFrame:
    """Close grows 1% a day with constant volume, so features are known."""
    data = _market(days)
    steps = np.arange(days)
    for symbol in SYMBOLS:
        rows = data["symbol"] == symbol
        close = 100 * 1.01**steps
        data.loc[rows, "close"] = close
        data.loc[rows, "open"] = close
        data.loc[rows, "high"] = close * 1.001
        data.loc[rows, "low"] = close * 0.999
        data.loc[rows, "volume"] = 150.0
    return data


def test_twelve_features_with_warmup_dropped():
    data = _market(100)
    features = compute_features(data)

    assert list(features.columns) == feature_columns()
    assert features.shape == (100 - WARMUP_DAYS, 12)
    assert features.index[0] == data["timestamp"].iloc[WARMUP_DAYS]
    assert np.isfinite(features.to_numpy()).all()


def test_features_match_hand_worked_values():
    features = compute_features(_steady_market(80))
    log_growth = np.log(1.01)

    row = features.iloc[0]
    for prefix in ("btc", "eth"):
        assert row[f"{prefix}_ret_1d"] == pytest.approx(log_growth)
        assert row[f"{prefix}_ret_5d"] == pytest.approx(5 * log_growth)
        assert row[f"{prefix}_ret_20d"] == pytest.approx(20 * log_growth)
        assert row[f"{prefix}_ret_60d"] == pytest.approx(60 * log_growth)
        assert row[f"{prefix}_vol_20d"] == pytest.approx(0, abs=1e-12)
        assert row[f"{prefix}_volume_change"] == pytest.approx(0, abs=1e-12)


def test_features_at_t_ignore_every_later_bar():
    days, t = 120, 90
    original = _market(days, seed=1)
    changed = original.copy()
    later = changed["timestamp"] > original["timestamp"].iloc[t]
    # Replace everything after day t with a different, valid market.
    changed.loc[later] = _market(days, seed=2).loc[later].to_numpy()

    truncated = original[
        original["timestamp"] <= original["timestamp"].iloc[t]
    ]
    day_t = original["timestamp"].iloc[t]

    expected = compute_features(original).loc[:day_t]
    pd.testing.assert_frame_equal(
        compute_features(changed).loc[:day_t], expected
    )
    pd.testing.assert_frame_equal(compute_features(truncated), expected)


def test_zero_volume_bars_are_reported_not_hidden():
    data = _market(100)
    data.loc[data["symbol"] == "BTC/USDT", "volume"] = 0.0

    with pytest.raises(ValueError, match="finite"):
        compute_features(data)


def test_scaler_uses_training_statistics_only(tmp_path):
    features = compute_features(_market(200))
    train, validation = features.iloc[:100], features.iloc[100:]

    scaler = FoldScaler().fit(train)

    np.testing.assert_allclose(scaler.mean_, train.mean(axis=0))
    np.testing.assert_allclose(scaler.std_, train.std(axis=0, ddof=0))
    np.testing.assert_allclose(
        scaler.transform(train).mean(axis=0), 0, atol=1e-9
    )
    # Validation is scaled with the training statistics, not its own.
    assert not np.allclose(scaler.transform(validation).mean(axis=0), 0)
    expected = (validation.to_numpy() - train.mean().to_numpy()) / train.std(
        ddof=0
    ).to_numpy()
    np.testing.assert_allclose(scaler.transform(validation), expected)

    scaler.save(tmp_path / "scaler.json")
    loaded = FoldScaler.load(tmp_path / "scaler.json")
    np.testing.assert_array_equal(
        loaded.transform(validation), scaler.transform(validation)
    )


def test_scaler_rejects_unfitted_mismatched_and_non_finite_input():
    features = compute_features(_market(100))

    with pytest.raises(ValueError, match="not been fitted"):
        FoldScaler().transform(features)
    scaler = FoldScaler().fit(features)
    with pytest.raises(ValueError, match="columns"):
        scaler.transform(features.iloc[:, :6])
    with pytest.raises(ValueError, match="finite"):
        scaler.transform(features.mask(features > 0))


def test_scaler_handles_constant_columns():
    constant = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0]})

    scaled = FoldScaler().fit(constant).transform(constant)

    assert np.isfinite(scaled).all()
    np.testing.assert_array_equal(scaled[:, 0], 0)
