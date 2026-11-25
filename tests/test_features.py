"""Market features, fold scaler and look-ahead guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advisor.features import FoldScaler, compute_features
from advisor.features.engineering import WARMUP_DAYS, feature_columns
from tests.helpers import daily_index, market_frame, ohlc, random_market


def _steady_market(days: int) -> pd.DataFrame:
    """Close grows 1% a day with constant volume, so features are known."""
    close = 100 * 1.01 ** np.arange(days)
    bars = {
        "open": close,
        "high": close * 1.001,
        "low": close * 0.999,
        "close": close,
    }
    return market_frame(daily_index(days), bars, bars, volume=150.0)


def _alternating_market(days: int, step: float) -> pd.DataFrame:
    """Log close steps up on odd days and down on even ones.

    Volume is 100 except for a spike of 200 on the first day that survives
    the warm-up, so volume and volatility have known values there.
    """
    moves = np.where(np.arange(days) % 2 == 1, step, -step)
    moves[0] = 0.0
    close = 100 * np.exp(np.cumsum(moves))
    volume = np.full(days, 100.0)
    volume[WARMUP_DAYS] = 200.0
    bars = {**ohlc(close, close, 0.001), "volume": volume}
    return market_frame(daily_index(days), bars, bars)


def test_twelve_features_with_warmup_dropped():
    """Output has the 12 named features, all finite, from day 60 onwards.

    The first 60 days are warm-up, so the first row is dated at index 60.
    """
    data = random_market(100)
    features = compute_features(data)

    assert list(features.columns) == feature_columns()
    assert features.shape == (100 - WARMUP_DAYS, 12)
    assert features.index[0] == data["timestamp"].iloc[WARMUP_DAYS]
    assert np.isfinite(features.to_numpy()).all()


def test_features_match_hand_worked_values():
    """A steady 1% daily climb gives hand-worked multiples of ln(1.01).

    The k-day log return is k * ln(1.01) and volatility and volume change
    are zero, for both BTC and ETH.
    """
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


def test_volatility_and_volume_change_follow_their_definitions():
    """Volatility and volume change on an alternating market are hand-worked.

    Volatility is the sample (ddof 1) standard deviation of 20 log returns,
    and volume change is the log of volume over its 20-day mean.
    """
    step = 0.02
    features = compute_features(_alternating_market(80, step))

    row = features.iloc[0]
    for prefix in ("btc", "eth"):
        # Last 20 log returns: ten of +step and ten of -step, so the sample
        # variance (ddof 1) is 20 * step**2 / 19.
        assert row[f"{prefix}_vol_20d"] == pytest.approx(
            step * np.sqrt(20 / 19)
        )
        # The spike joins its own 20-day mean: (19 * 100 + 200) / 20.
        assert row[f"{prefix}_volume_change"] == pytest.approx(
            np.log(200 / 105)
        )
        assert row[f"{prefix}_ret_1d"] == pytest.approx(-step)
        assert row[f"{prefix}_ret_5d"] == pytest.approx(-step)
        assert row[f"{prefix}_ret_20d"] == pytest.approx(0, abs=1e-12)


def test_features_do_not_depend_on_row_order_or_change_the_input():
    """Shuffled input rows give identical features and the input is untouched.

    The copy taken before the call proves compute_features neither sorts
    nor otherwise mutates the caller's frame in place.
    """
    data = random_market(100, seed=4)
    before = data.copy()

    shuffled = data.sample(frac=1.0, random_state=0)

    pd.testing.assert_frame_equal(
        compute_features(shuffled), compute_features(data)
    )
    pd.testing.assert_frame_equal(data, before)


def test_features_at_t_ignore_every_later_bar():
    """Features up to day t are identical whatever happens after day t.

    Replacing, or simply dropping, all later bars must not change them: a
    leak from the future would make backtests look better than live trading.
    """
    days, t = 120, 90
    original = random_market(days, seed=1)
    changed = original.copy()
    later = changed["timestamp"] > original["timestamp"].iloc[t]
    # Replace everything after day t with a different, valid market.
    changed.loc[later] = random_market(days, seed=2).loc[later].to_numpy()

    truncated = original[
        original["timestamp"] <= original["timestamp"].iloc[t]
    ]
    day_t = original["timestamp"].iloc[t]

    expected = compute_features(original).loc[:day_t]
    pd.testing.assert_frame_equal(
        compute_features(changed).loc[:day_t], expected
    )
    pd.testing.assert_frame_equal(compute_features(truncated), expected)


@pytest.mark.parametrize("zero_days", [slice(None), slice(70, 71)])
def test_zero_volume_bars_are_reported_not_hidden(zero_days):
    """Zero-volume BTC bars make compute_features raise, not emit NaN.

    The parameter axis is how many days are zero: all of them, or just one.
    """
    # Every volume zero gives 0/0; one zero bar gives log(0) on that day.
    data = random_market(100)
    btc_rows = data.index[data["symbol"] == "BTC/USDT"][zero_days]
    data.loc[btc_rows, "volume"] = 0.0

    with pytest.raises(ValueError, match="finite"):
        compute_features(data)


def test_scaler_uses_training_statistics_only(tmp_path):
    """The scaler's mean and std come from training rows and are reused as is.

    Validation rows are scaled with the training statistics, and a saved
    scaler reloads to give bit-identical output.
    """
    features = compute_features(random_market(200))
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
    """transform rejects an unfitted scaler, wrong columns and NaNs."""
    features = compute_features(random_market(100))

    with pytest.raises(ValueError, match="not been fitted"):
        FoldScaler().transform(features)
    scaler = FoldScaler().fit(features)
    with pytest.raises(ValueError, match="columns"):
        scaler.transform(features.iloc[:, :6])
    with pytest.raises(ValueError, match="finite"):
        scaler.transform(features.mask(features > 0))


@pytest.mark.parametrize(
    ("training", "error", "message"),
    [
        (
            pd.DataFrame({"a": pd.Series([], dtype=float)}),
            ValueError,
            "at least one row",
        ),
        (pd.DataFrame({"a": [1.0, np.nan]}), ValueError, "finite"),
        (np.ones((3, 2)), TypeError, "DataFrame"),
    ],
)
def test_scaler_fit_rejects_empty_non_finite_and_non_frame_input(
    training, error, message
):
    """fit rejects bad training data and leaves the scaler unfitted.

    The parameter axis is the bad input: empty frame, NaN values, or an
    ndarray rather than a DataFrame.
    """
    scaler = FoldScaler()

    with pytest.raises(error, match=message):
        scaler.fit(training)

    # A failed fit must not leave half-fitted state behind.
    assert scaler.mean_ is None
    assert scaler.std_ is None
    assert scaler.columns_ is None


def test_unfitted_scaler_cannot_be_saved(tmp_path):
    """Saving an unfitted scaler raises and writes no file."""
    path = tmp_path / "scaler.json"

    with pytest.raises(ValueError, match="not been fitted"):
        FoldScaler().save(path)

    assert not path.exists()


def test_scaler_handles_constant_columns():
    """A zero-variance column scales to exactly zero, not NaN or infinity."""
    constant = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0]})

    scaled = FoldScaler().fit(constant).transform(constant)

    assert np.isfinite(scaled).all()
    np.testing.assert_array_equal(scaled[:, 0], 0)


def test_scaler_treats_roundoff_constant_as_constant_and_keeps_frame_labels():
    """A column varying only by float round-off is constant, not blown up.

    Dividing by its ~1e-16 std would give values near one; transform_frame
    also keeps the input index and column labels.
    """
    epsilon = np.finfo(float).eps
    features = pd.DataFrame(
        {"almost_constant": [1.0 - epsilon, 1.0, 1.0 + epsilon]},
        index=daily_index(3),
    )
    scaler = FoldScaler().fit(features)

    transformed = scaler.transform_frame(features)

    assert transformed.index.equals(features.index)
    assert transformed.columns.equals(features.columns)
    np.testing.assert_allclose(transformed["almost_constant"], 0, atol=1e-14)
