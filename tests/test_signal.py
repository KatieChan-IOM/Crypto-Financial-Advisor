"""Tests for the signal-existence statistics (autocorrelation and rank IC)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as scipy_stats

from advisor.eval.signal import (
    RankIC,
    autocorrelation,
    autocorrelation_band,
    rank_correlation,
    rank_ic,
)


def test_autocorrelation_matches_hand_arithmetic():
    """The estimator is the lagged cross-product over the total variation.

    For 1 to 5 the deviations are -2, -1, 0, 1, 2 (sum of squares 10); at lag
    1 the cross-products sum to 2 + 0 + 0 + 2 = 4 and at lag 2 to 0 - 1 + 0.
    """
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    assert autocorrelation(values, 1) == pytest.approx(0.4)
    assert autocorrelation(values, 2) == pytest.approx(-0.1)


def test_autocorrelation_recovers_an_ar1_process():
    """An AR(1) series with coefficient 0.5 has autocorrelations 0.5, 0.25."""
    rng = np.random.default_rng(0)
    noise = rng.normal(size=20_000)
    series = np.zeros_like(noise)
    for step in range(1, len(noise)):
        series[step] = 0.5 * series[step - 1] + noise[step]

    assert autocorrelation(series, 1) == pytest.approx(0.5, abs=0.03)
    assert autocorrelation(series, 2) == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize(
    ("values", "lag"),
    [
        (np.array([1.0, 2.0, 3.0]), 0),
        (np.array([1.0, 2.0, 3.0]), 3),
        (np.array([1.0, 2.0, 3.0]), 1.0),
        (np.array([[1.0, 2.0], [3.0, 4.0]]), 1),
        (np.array([1.0, np.nan, 3.0]), 1),
    ],
)
def test_autocorrelation_rejects_invalid_arguments(values, lag):
    """A bad lag, shape or non-finite value raises."""
    with pytest.raises(ValueError, match="lag|values"):
        autocorrelation(values, lag)


def test_autocorrelation_needs_varying_values():
    """A constant series has no autocorrelation to estimate."""
    with pytest.raises(ValueError, match="must vary"):
        autocorrelation(np.full(10, 2.0), 1)


def test_autocorrelation_band_is_1_96_over_root_n():
    """The white-noise band is 1.96 / sqrt(n): 0.196 for 100 observations."""
    assert autocorrelation_band(100) == pytest.approx(0.196)
    assert autocorrelation_band(577) == pytest.approx(1.96 / math.sqrt(577))
    with pytest.raises(ValueError, match="n_obs"):
        autocorrelation_band(0)


def test_rank_correlation_matches_hand_arithmetic_and_scipy():
    """Spearman is 1 - 6 * sum(d^2) / (n (n^2 - 1)); ties share ranks.

    For ranks (1, 2, 3, 4) against (1, 3, 2, 4) the rank differences are
    (0, 1, -1, 0): 1 - 6 * 2 / 60 = 0.8. With ties it must agree with SciPy.
    """
    assert rank_correlation(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 3.0, 2.0, 4.0])
    ) == pytest.approx(0.8)
    rng = np.random.default_rng(1)
    x = rng.integers(0, 6, 200).astype(float)
    y = x + rng.normal(size=200)
    assert rank_correlation(x, y) == pytest.approx(
        scipy_stats.spearmanr(x, y).statistic
    )
    assert rank_correlation(x, np.exp(x)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("x", "y", "message"),
    [
        (np.ones(5), np.arange(5.0), "must both vary"),
        (np.arange(5.0), np.arange(4.0), "same length"),
        (np.arange(2.0), np.arange(2.0), "three observations"),
        (np.array([1.0, np.nan, 3.0]), np.arange(3.0), "finite"),
    ],
)
def test_rank_correlation_rejects_invalid_pairs(x, y, message):
    """Constant, mismatched, too-short or non-finite inputs raise."""
    with pytest.raises(ValueError, match=message):
        rank_correlation(x, y)


def test_rank_ic_detects_a_real_relationship_and_not_noise():
    """A feature plus noise has a significant IC; independent noise does not.

    The signal case has an interval that excludes zero and a tiny p-value;
    the null case has an interval around zero and a large one. The result is
    seeded, so it repeats exactly, and a different seed differs slightly.
    """
    rng = np.random.default_rng(2)
    feature = rng.normal(size=500)
    related = 0.3 * feature + rng.normal(size=500)
    unrelated = rng.normal(size=500)
    signal = rank_ic(feature, related, block_length=5, seed=1)
    null = rank_ic(feature, unrelated, block_length=5, seed=1)

    assert isinstance(signal, RankIC)
    assert signal.ci_low > 0
    assert signal.p_value < 0.001
    assert signal.ic == pytest.approx(0.28, abs=0.08)
    assert null.ci_low < 0 < null.ci_high
    assert null.p_value > 0.05
    assert signal == rank_ic(feature, related, block_length=5, seed=1)
    assert null != rank_ic(feature, unrelated, block_length=5, seed=2)


def test_rank_ic_standard_error_matches_theory_for_independent_noise():
    """For iid noise the bootstrap SE of the IC is about 1 / sqrt(n)."""
    rng = np.random.default_rng(3)

    result = rank_ic(
        rng.normal(size=400),
        rng.normal(size=400),
        block_length=1,
        seed=0,
        n_boot=1999,
    )

    assert result.standard_error == pytest.approx(1 / math.sqrt(400), rel=0.15)


def test_a_perfect_relationship_has_zero_standard_error_and_p_value():
    """When every resample correlates perfectly, SE is 0 and p is 0."""
    values = np.arange(30.0)

    result = rank_ic(values, values**3, block_length=3, seed=0, n_boot=50)

    assert result.ic == pytest.approx(1.0)
    assert result.standard_error < 1e-12
    assert result.p_value < 1e-12


def test_rank_ic_rejects_a_bad_confidence():
    """The confidence level must be strictly between 0 and 1."""
    with pytest.raises(ValueError, match="confidence"):
        rank_ic(
            np.arange(10.0),
            np.arange(10.0)[::-1] + np.arange(10.0) ** 2,
            block_length=2,
            seed=0,
            confidence=1.0,
        )
