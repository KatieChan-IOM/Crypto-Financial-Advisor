"""Tests for the Sharpe-ratio statistics in advisor.eval.stats.

Reference values come from hand arithmetic, from SciPy's moment functions
(independent of the module's own moment code) and from a scalar translation
of the published standard-error algorithm.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as scipy_stats

from advisor.eval import stats as stats_module
from advisor.eval.stats import (
    EULER_GAMMA,
    SharpeDifferenceTest,
    _difference_standard_error,
    bootstrap_sharpe_interval,
    circular_block_indices,
    cumulative_return,
    default_block_length,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    has_variation,
    holm_adjust,
    minimum_detectable_difference,
    probabilistic_sharpe_ratio,
    rescaled_standard_error,
    sharpe_difference_test,
    sharpe_ratio,
    sharpe_standard_error,
)

SMALL = np.array([0.01, -0.02, 0.03, 0.0, 0.02])


def _normal(mean: float, std: float, n: int, seed: int) -> np.ndarray:
    """Return n iid normal daily returns from a seeded generator."""
    return np.random.default_rng(seed).normal(mean, std, n)


def test_cumulative_return_compounds_daily_returns():
    """The cumulative return is prod(1 + r) - 1: +10% then -10% is -1%."""
    assert cumulative_return(np.array([0.10, -0.10])) == pytest.approx(-0.01)
    assert cumulative_return(np.array([0.0, 0.0])) == 0.0
    with pytest.raises(ValueError, match="above -100%"):
        cumulative_return(np.array([0.1, -1.0]))


def test_sharpe_ratio_matches_hand_arithmetic():
    """The annualised Sharpe ratio is mean / sample sd times sqrt(365).

    SMALL has mean 0.008 and squared deviations summing to 0.00148, so the
    sample variance is 0.00148 / 4 = 0.00037.
    """
    expected = 0.008 / math.sqrt(0.00037) * math.sqrt(365)

    assert sharpe_ratio(SMALL) == pytest.approx(expected)
    assert sharpe_ratio(SMALL, periods_per_year=252) == pytest.approx(
        0.008 / math.sqrt(0.00037) * math.sqrt(252)
    )


@pytest.mark.parametrize(
    "returns",
    [np.zeros(5), np.full(5, 0.1), np.array([0.1, 0.1, 0.1 + 1e-17])],
)
def test_constant_returns_have_no_sharpe_ratio(returns):
    """A constant series (or one constant up to rounding) has no Sharpe."""
    assert not has_variation(returns)
    with pytest.raises(ValueError, match="must vary"):
        sharpe_ratio(returns)


@pytest.mark.parametrize(
    "returns",
    [np.array([0.1]), np.array([[0.1, 0.2]]), np.array([0.1, np.nan])],
)
def test_invalid_returns_are_rejected(returns):
    """Too few, multi-dimensional or non-finite returns raise."""
    with pytest.raises(ValueError, match="returns must"):
        sharpe_ratio(returns)


@pytest.mark.parametrize("periods", [0, -1, 2.5, True])
def test_periods_per_year_must_be_a_positive_int(periods):
    """A zero, negative, fractional or boolean period count is refused."""
    with pytest.raises(ValueError, match="periods_per_year"):
        sharpe_ratio(SMALL, periods_per_year=periods)


def test_standard_error_follows_the_non_normal_formula():
    """The standard error equals the Mertens formula with SciPy's moments.

    The data are skewed (lognormal), so the skewness and kurtosis terms
    matter: the result differs from the normal-theory value.
    """
    returns = np.random.default_rng(5).lognormal(0, 0.5, 400) - 1.05
    sr = returns.mean() / returns.std(ddof=1)
    skew = scipy_stats.skew(returns)
    kurt = scipy_stats.kurtosis(returns, fisher=False)
    expected = math.sqrt(
        (1 - skew * sr + (kurt - 1) / 4 * sr**2) / (len(returns) - 1) * 365
    )
    normal_theory = math.sqrt((1 + sr**2 / 2) / len(returns) * 365)

    assert sharpe_standard_error(returns) == pytest.approx(expected)
    assert abs(expected - normal_theory) > 0.01 * normal_theory


def test_standard_error_is_about_two_for_a_92_day_slice():
    """A 92-day daily series has an annualised Sharpe SE of about 2.

    This is the figure quoted in the docs: sqrt(365 / 92) is about 1.99 for
    a Sharpe ratio near zero.
    """
    returns = _normal(0.0, 0.02, 92, seed=1)

    assert sharpe_standard_error(returns) == pytest.approx(2.0, abs=0.15)


def test_holm_adjustment_matches_a_hand_worked_example():
    """Holm multiplies the k-th smallest p by m - k + 1 and keeps the order.

    For p = 0.01, 0.04, 0.03, 0.005 (m = 4): sorted 0.005, 0.01, 0.03, 0.04
    become 0.02, 0.03, 0.06, 0.04; the running maximum lifts the last to
    0.06. Results are returned in the input order, capped at 1.
    """
    adjusted = holm_adjust(np.array([0.01, 0.04, 0.03, 0.005]))

    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(holm_adjust(np.array([0.6, 0.7])), [1.0, 1.0])
    np.testing.assert_allclose(holm_adjust(np.array([0.2])), [0.2])


@pytest.mark.parametrize(
    "p_values",
    [np.array([]), np.array([[0.1]]), np.array([-0.1]), np.array([1.1])],
)
def test_holm_adjustment_rejects_invalid_p_values(p_values):
    """Empty, 2D or out-of-range p-values are refused."""
    with pytest.raises(ValueError, match="p_values"):
        holm_adjust(p_values)


def test_a_non_positive_variance_factor_is_refused(monkeypatch):
    """Moments that would make the Sharpe variance negative are rejected.

    No real distribution does this (kurtosis is at least skew^2 + 1), so the
    guard is exercised by forcing impossible moments.
    """
    monkeypatch.setattr(stats_module, "_moments", lambda _values: (10.0, 1.0))

    with pytest.raises(ValueError, match="variance factor"):
        sharpe_standard_error(_normal(0.01, 0.01, 50, seed=1))


def test_psr_is_one_half_at_its_own_estimate_and_orders_benchmarks():
    """PSR is 0.5 against the estimate itself and falls as the bar rises."""
    returns = _normal(0.001, 0.01, 300, seed=2)
    own = sharpe_ratio(returns)

    assert probabilistic_sharpe_ratio(returns, own) == pytest.approx(0.5)
    assert (
        probabilistic_sharpe_ratio(returns, own - 1)
        > 0.5
        > probabilistic_sharpe_ratio(returns, own + 1)
    )
    assert probabilistic_sharpe_ratio(
        _normal(0.01, 0.01, 2000, seed=3)
    ) == pytest.approx(1.0)


def test_psr_matches_the_formula_with_scipy_moments():
    """PSR is the normal CDF of the scaled Sharpe gap (hand-built here)."""
    returns = np.random.default_rng(6).lognormal(0, 0.4, 250) - 1.0
    benchmark_annual = 0.5
    sr = returns.mean() / returns.std(ddof=1)
    skew = scipy_stats.skew(returns)
    kurt = scipy_stats.kurtosis(returns, fisher=False)
    z = (
        (sr - benchmark_annual / math.sqrt(365))
        * math.sqrt(len(returns) - 1)
        / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    )

    assert probabilistic_sharpe_ratio(
        returns, benchmark_annual
    ) == pytest.approx(scipy_stats.norm.cdf(z))


def test_psr_rejects_a_non_finite_benchmark():
    """An infinite or NaN benchmark Sharpe ratio is refused."""
    with pytest.raises(ValueError, match="benchmark_sharpe"):
        probabilistic_sharpe_ratio(SMALL, float("inf"))


def test_expected_max_sharpe_matches_the_published_quantile_formula():
    """The expected maximum is sqrt(V) * ((1 - g) z(1 - 1/N) + g z(1 - 1/Ne)).

    For N = 100 and V = 1 the two quantiles are about 2.3263 and 2.6803, so
    the value is 0.42278 * 2.3263 + 0.57722 * 2.6803 = 2.5306.
    """
    assert pytest.approx(0.5772157) == EULER_GAMMA
    assert expected_max_sharpe(100, 1.0) == pytest.approx(2.5306, abs=1e-3)
    assert expected_max_sharpe(100, 4.0) == pytest.approx(
        2 * expected_max_sharpe(100, 1.0)
    )
    assert expected_max_sharpe(1, 9.0) == 0.0
    assert expected_max_sharpe(1000, 1.0) > expected_max_sharpe(10, 1.0)


@pytest.mark.parametrize(
    ("trials", "variance"),
    [(0, 1.0), (2.0, 1.0), (True, 1.0), (5, -1.0), (5, float("nan"))],
)
def test_expected_max_sharpe_rejects_invalid_arguments(trials, variance):
    """A non-positive or non-int trial count, or a bad variance, raises."""
    with pytest.raises(ValueError, match="n_trials|sharpe_variance"):
        expected_max_sharpe(trials, variance)


def test_deflated_sharpe_uses_the_trial_count_and_spread():
    """DSR is PSR against the expected best of the trials.

    With identical trial Sharpe ratios there is no spread and the bar is 0,
    so DSR equals PSR against 0. With a wide spread of trials the bar rises
    and DSR falls; it equals PSR against the hand-computed expected maximum.
    """
    returns = _normal(0.001, 0.01, 400, seed=4)
    own = sharpe_ratio(returns)
    flat = np.full(5, own)
    spread = np.array([own, -1.0, 0.5, 1.5, -0.5])
    per_period = spread / math.sqrt(365)
    bar = expected_max_sharpe(5, float(np.var(per_period, ddof=1)))

    assert deflated_sharpe_ratio(returns, flat) == pytest.approx(
        probabilistic_sharpe_ratio(returns, 0.0)
    )
    assert deflated_sharpe_ratio(returns, spread) == pytest.approx(
        probabilistic_sharpe_ratio(returns, bar * math.sqrt(365))
    )
    assert deflated_sharpe_ratio(returns, spread) < (
        probabilistic_sharpe_ratio(returns, 0.0)
    )


@pytest.mark.parametrize(
    "trials", [np.array([1.0]), np.array([1.0, np.inf]), np.ones((2, 2))]
)
def test_deflated_sharpe_needs_at_least_two_finite_trials(trials):
    """One trial, a non-finite Sharpe or a 2D array is rejected."""
    with pytest.raises(ValueError, match="trial_sharpes"):
        deflated_sharpe_ratio(SMALL, trials)


def test_default_block_length_is_the_cube_root_rule():
    """The default is round(n ** (1/3)), at least 1."""
    assert default_block_length(92) == 5
    assert default_block_length(1000) == 10
    assert default_block_length(1) == 1
    with pytest.raises(ValueError, match="n_obs"):
        default_block_length(0)


def test_circular_blocks_are_consecutive_and_wrap():
    """Each resample is made of consecutive runs of indices that wrap round.

    With 10 observations and blocks of 4, a column holds three blocks cut to
    10 rows; inside a block the index rises by one modulo 10.
    """
    rng = np.random.default_rng(0)

    indices = circular_block_indices(10, 50, 4, rng)

    assert indices.shape == (10, 50)
    assert indices.min() >= 0
    assert indices.max() <= 9
    steps = np.diff(indices, axis=0) % 10
    within_block = np.ones(9, dtype=bool)
    within_block[[3, 7]] = False
    assert (steps[within_block] == 1).all()
    assert (indices == 9).any()
    # Some blocks start near the end and wrap to 0.
    assert ((indices[:-1] == 9) & (indices[1:] == 0)).any()


def test_bootstrap_interval_is_reproducible_and_tracks_the_standard_error():
    """The interval is seeded, contains the estimate and is about 1.96 SE wide.

    For 2,000 near-uncorrelated daily returns the bootstrap half-width is
    close to the analytic 1.96 standard errors.
    """
    returns = _normal(0.001, 0.02, 2000, seed=7)
    first = bootstrap_sharpe_interval(returns, block_length=5, seed=3)
    again = bootstrap_sharpe_interval(returns, block_length=5, seed=3)
    other = bootstrap_sharpe_interval(returns, block_length=5, seed=4)

    assert first == again
    assert first != other
    low, high = first
    assert low < sharpe_ratio(returns) < high
    half_width = (high - low) / 2
    assert half_width == pytest.approx(
        1.96 * sharpe_standard_error(returns), rel=0.2
    )


def test_bootstrap_interval_widens_with_confidence_and_shrinks_with_data():
    """A 99% interval contains the 90% one, and more data narrows it."""
    returns = _normal(0.001, 0.02, 400, seed=8)
    narrow = bootstrap_sharpe_interval(
        returns, block_length=4, seed=1, confidence=0.90
    )
    wide = bootstrap_sharpe_interval(
        returns, block_length=4, seed=1, confidence=0.99
    )
    short = bootstrap_sharpe_interval(returns[:100], block_length=4, seed=1)
    long = bootstrap_sharpe_interval(returns, block_length=4, seed=1)

    assert wide[0] <= narrow[0] < narrow[1] <= wide[1]
    assert short[1] - short[0] > long[1] - long[0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"block_length": 0, "seed": 1}, "block_length"),
        ({"block_length": 6, "seed": 1}, "block_length"),
        ({"block_length": 2, "seed": -1}, "seed"),
        ({"block_length": 2, "seed": 1, "n_boot": 0}, "n_boot"),
        ({"block_length": 2, "seed": 1, "confidence": 1.0}, "confidence"),
    ],
)
def test_bootstrap_interval_rejects_invalid_settings(kwargs, message):
    """Block length outside 1..n, a bad seed, count or confidence raises."""
    with pytest.raises(ValueError, match=message):
        bootstrap_sharpe_interval(SMALL, **kwargs)


def test_bootstrap_interval_needs_varying_returns():
    """A constant series has no Sharpe ratio to put an interval around."""
    with pytest.raises(ValueError, match="must vary"):
        bootstrap_sharpe_interval(np.zeros(5), block_length=2, seed=1)


def _reference_standard_error(x: np.ndarray, y: np.ndarray, b: int) -> float:
    """Scalar translation of Ledoit and Wolf's ratio-form standard error.

    Written as loops over observations, following the published algorithm
    (and the R implementation in PeerPerformance) line by line, so it shares
    no code with the vectorised version under test.
    """
    n = len(x)
    mean_x, mean_y = sum(x) / n, sum(y) / n
    second_x = sum(v * v for v in x) / n
    second_y = sum(v * v for v in y) / n
    var_x, var_y = second_x - mean_x**2, second_y - mean_y**2
    gradient = [
        second_x / var_x**1.5,
        -second_y / var_y**1.5,
        -0.5 * mean_x / var_x**1.5,
        0.5 * mean_y / var_y**1.5,
    ]
    rows = [
        [
            x[t] - mean_x,
            y[t] - mean_y,
            x[t] ** 2 - second_x,
            y[t] ** 2 - second_y,
        ]
        for t in range(n)
    ]
    psi = [[0.0] * 4 for _ in range(4)]
    if b == 1:
        for i in range(4):
            for j in range(4):
                psi[i][j] = sum(r[i] * r[j] for r in rows) / (n - 1)
    else:
        blocks = n // b
        for k in range(blocks):
            zeta = [
                math.sqrt(b)
                * sum(rows[t][i] for t in range(k * b, (k + 1) * b))
                / b
                for i in range(4)
            ]
            for i in range(4):
                for j in range(4):
                    psi[i][j] += zeta[i] * zeta[j] / blocks
    quadratic = sum(
        gradient[i] * psi[i][j] * gradient[j]
        for i in range(4)
        for j in range(4)
    )
    return math.sqrt(quadratic / n)


@pytest.mark.parametrize("block_length", [1, 5, 7])
def test_standard_error_matches_the_scalar_reference(block_length):
    """The vectorised standard error equals the loop translation.

    This holds for the sample (one column) and for a batch of columns, with
    a block length that divides the sample (5) and one that leaves a
    remainder (7).
    """
    x = _normal(0.001, 0.02, 100, seed=9)
    y = 0.5 * x + _normal(0.0005, 0.02, 100, seed=10)
    batch_x = np.column_stack([x, x[::-1], x**3 + 1.0])
    batch_y = np.column_stack([y, y[::-1], -y])

    single = _difference_standard_error(x[:, None], y[:, None], block_length)
    batch = _difference_standard_error(batch_x, batch_y, block_length)

    assert single[0] == pytest.approx(
        _reference_standard_error(list(x), list(y), block_length)
    )
    for column in range(3):
        assert batch[column] == pytest.approx(
            _reference_standard_error(
                list(batch_x[:, column]),
                list(batch_y[:, column]),
                block_length,
            )
        )


def test_standard_error_of_independent_series_matches_delta_method_theory():
    """For independent normal series SE^2 is about (2 + (a + b) / 2) / n.

    Here a and b are the squared Sharpe ratios. This is the sum of the two Lo
    variances, a closed form the estimator must approach on a long sample.
    """
    n = 40_000
    x = _normal(0.002, 0.01, n, seed=11)
    y = _normal(0.001, 0.01, n, seed=12)
    sr_x, sr_y = 0.2, 0.1
    expected = math.sqrt((2 + (sr_x**2 + sr_y**2) / 2) / n)

    measured = _difference_standard_error(x[:, None], y[:, None], 1)[0]

    assert measured == pytest.approx(expected, rel=0.05)


def test_identical_series_cannot_be_told_apart():
    """Equal series give a zero difference and statistic and p-value 1."""
    returns = _normal(0.001, 0.02, 120, seed=13)

    result = sharpe_difference_test(
        returns, returns.copy(), block_length=4, seed=1, n_boot=199
    )

    assert isinstance(result, SharpeDifferenceTest)
    assert result.difference == 0.0
    assert result.statistic == 0.0
    assert result.p_value == 1.0
    assert result.block_length == 4
    assert result.n_boot == 199


def test_a_clear_difference_is_detected_and_swapping_flips_its_sign():
    """A large Sharpe gap on a long sample gives a tiny p-value.

    Swapping the strategies negates the difference and statistic but leaves
    the standard error and p-value unchanged.
    """
    strong = _normal(0.004, 0.01, 500, seed=14)
    weak = _normal(-0.002, 0.01, 500, seed=15)

    forward = sharpe_difference_test(
        strong, weak, block_length=1, seed=5, n_boot=499
    )
    backward = sharpe_difference_test(
        weak, strong, block_length=1, seed=5, n_boot=499
    )

    assert forward.p_value <= 0.01
    assert forward.difference > 0
    assert backward.difference == pytest.approx(-forward.difference)
    assert backward.statistic == pytest.approx(-forward.statistic)
    assert backward.standard_error == pytest.approx(forward.standard_error)
    assert backward.p_value == forward.p_value


def test_test_is_reproducible_and_calibrated_under_the_null():
    """The same seed repeats the p-value, and a true null is rarely rejected.

    Forty pairs of independent series with the same Sharpe ratio are tested
    at 5%; a calibrated test rejects about 2 of them, and this guards
    against one that rejects far too often.
    """
    first = _normal(0.001, 0.01, 250, seed=16)
    second = _normal(0.001, 0.01, 250, seed=17)
    run = sharpe_difference_test(
        first, second, block_length=1, seed=2, n_boot=199
    )
    assert run == sharpe_difference_test(
        first, second, block_length=1, seed=2, n_boot=199
    )

    rejections = 0
    for index in range(40):
        result = sharpe_difference_test(
            _normal(0.001, 0.01, 250, seed=100 + index),
            _normal(0.001, 0.01, 250, seed=200 + index),
            block_length=1,
            seed=index,
            n_boot=199,
        )
        rejections += result.p_value < 0.05
    assert rejections <= 8


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        (np.arange(5.0), np.arange(6.0), "same days"),
        (np.zeros(5), np.arange(5.0), "must vary"),
        (np.arange(5.0), np.zeros(5), "must vary"),
    ],
)
def test_difference_test_rejects_mismatched_or_constant_series(
    first, second, message
):
    """Unequal lengths or a constant series raise before any resampling."""
    with pytest.raises(ValueError, match=message):
        sharpe_difference_test(first, second, block_length=1, seed=1)


def test_difference_without_a_standard_error_is_refused(monkeypatch):
    """A Sharpe gap that has no standard error cannot be tested.

    The estimator never returns 0 for different series on real data, so the
    guard is exercised by forcing it; without it the statistic would divide
    by zero.
    """
    monkeypatch.setattr(
        stats_module,
        "_difference_standard_error",
        lambda x, y, _block_length: np.zeros(x.shape[1]),
    )

    with pytest.raises(ValueError, match="no standard error"):
        sharpe_difference_test(
            _normal(0.001, 0.01, 50, seed=1),
            _normal(-0.001, 0.01, 50, seed=2),
            block_length=1,
            seed=1,
        )


def test_one_sided_test_only_rewards_a_difference_in_its_direction():
    """With alternative "greater", a strong first strategy gives a small p
    and a weak one a large p; one-sided p is about half the two-sided one.
    """
    strong = _normal(0.002, 0.01, 400, seed=31)
    weak = _normal(0.0, 0.01, 400, seed=32)
    settings = {"block_length": 1, "seed": 4, "n_boot": 999}

    two_sided = sharpe_difference_test(strong, weak, **settings)
    greater = sharpe_difference_test(
        strong, weak, alternative="greater", **settings
    )
    wrong_way = sharpe_difference_test(
        weak, strong, alternative="greater", **settings
    )

    assert greater.alternative == "greater"
    assert two_sided.alternative == "two-sided"
    assert greater.statistic == pytest.approx(two_sided.statistic)
    assert greater.p_value < two_sided.p_value
    assert greater.p_value == pytest.approx(two_sided.p_value / 2, abs=0.03)
    assert wrong_way.p_value > 0.9


def test_one_sided_test_is_calibrated_under_the_null():
    """A true null is rejected at about the nominal 5% rate, one-sided too."""
    rejections = 0
    for index in range(40):
        result = sharpe_difference_test(
            _normal(0.001, 0.01, 250, seed=300 + index),
            _normal(0.001, 0.01, 250, seed=400 + index),
            block_length=1,
            seed=index,
            n_boot=199,
            alternative="greater",
        )
        rejections += result.p_value < 0.05
    assert rejections <= 8


def test_an_unknown_alternative_is_refused():
    """Only "two-sided" and "greater" are tests the Evaluation Plan names."""
    with pytest.raises(ValueError, match="alternative"):
        sharpe_difference_test(
            _normal(0.001, 0.01, 50, seed=1),
            _normal(0.0, 0.01, 50, seed=2),
            block_length=1,
            seed=1,
            alternative="less",  # type: ignore[arg-type]
        )


def test_minimum_detectable_difference_matches_the_normal_formula():
    """(z(1 - a) + z(power)) * SE, with a shrunk by the comparison count.

    The textbook one-sided 5%, 80% multiplier is 1.645 + 0.842 = 2.486;
    two-sided it is 1.960 + 0.842 = 2.802; Holm over three comparisons
    tests the smallest p-value at 5% / 3.
    """
    assert minimum_detectable_difference(1.0) == pytest.approx(2.486, abs=1e-3)
    assert minimum_detectable_difference(
        1.0, alternative="two-sided"
    ) == pytest.approx(2.802, abs=1e-3)
    three = minimum_detectable_difference(0.5, comparisons=3)
    assert three == pytest.approx(0.5 * (2.128 + 0.842), abs=1e-3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"standard_error": 0.0},
        {"standard_error": math.nan},
        {"standard_error": 1.0, "alpha": 1.0},
        {"standard_error": 1.0, "power": 0.0},
        {"standard_error": 1.0, "comparisons": 0},
        {"standard_error": 1.0, "alternative": "less"},
    ],
)
def test_minimum_detectable_difference_rejects_invalid_settings(kwargs):
    """Settings that define no test raise instead of returning a number."""
    with pytest.raises(ValueError):
        minimum_detectable_difference(**kwargs)


def test_rescaled_standard_error_follows_the_square_root_law():
    """Four times the days halves the standard error."""
    assert rescaled_standard_error(2.0, 92, 368) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        rescaled_standard_error(2.0, 0, 368)
    with pytest.raises(ValueError):
        rescaled_standard_error(-1.0, 92, 368)
