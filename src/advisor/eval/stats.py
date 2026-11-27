"""Sharpe-ratio statistics: intervals, PSR, DSR and a paired-difference test.

The paired test is the Ledoit-Wolf test of a Sharpe-ratio difference.

A Sharpe ratio over a few months is a very noisy number (about 2 in annual
terms over 92 days), so a point estimate alone supports no ranking and no
"beats the baseline" claim. These functions put an uncertainty on it and
implement the tests the Evaluation Plan names (H1 and H1b), so they can be
checked now on the prototype's returns and on synthetic data rather than for
the first time on the real test blocks.

Conventions:

* Inputs are daily net simple returns (fractions), oldest first. Sharpe
  ratios use a zero risk-free rate, the sample standard deviation (ddof 1)
  and are annualised with periods_per_year (365, as in calculate_metrics).
* The probabilistic and deflated Sharpe ratio, and the expected maximum
  Sharpe ratio, work with per-period Sharpe ratios internally, as in the
  papers; the public arguments and results use annualised ones unless a
  function says otherwise.
* Kurtosis is the raw fourth standardised moment (3 for a normal
  distribution), and skewness and kurtosis use population moments (ddof 0).
* Resampling is a circular block bootstrap with an explicit seed, so every
  interval and p-value is reproducible.

References: Lo (2002), "The Statistics of Sharpe Ratios"; Mertens (2002) for
the non-normal standard error; Bailey and Lopez de Prado (2012), "The Sharpe
Ratio Efficient Frontier", and (2014), "The Deflated Sharpe Ratio"; Ledoit and
Wolf (2008), "Robust performance hypothesis testing with the Sharpe ratio".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np

DEFAULT_PERIODS_PER_YEAR = 365
# Euler-Mascheroni constant, used by the expected maximum of N Sharpe ratios.
EULER_GAMMA = 0.5772156649015329
_STANDARD_NORMAL = NormalDist()
Alternative = Literal["two-sided", "greater"]


def _validated_returns(returns: np.ndarray) -> np.ndarray:
    """Return returns as a finite 1D float array of at least two values."""
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("returns must be a 1D array of at least two values")
    if not np.isfinite(values).all():
        raise ValueError("returns must be finite")
    return values


def _validated_periods(periods_per_year: int) -> int:
    """Return periods_per_year, which must be a positive int."""
    if type(periods_per_year) is not int or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")
    return periods_per_year


def has_variation(returns: np.ndarray) -> bool:
    """Return whether the returns vary beyond float noise.

    A constant series (for example a strategy that stays in cash) has no
    defined Sharpe ratio. The tolerance matches calculate_metrics: a
    deviation within a few ulps of the returns' scale counts as none.
    """
    values = _validated_returns(returns)
    noise = 8 * np.finfo(float).eps * float(np.max(np.abs(values)))
    return bool(np.std(values, ddof=1) > noise)


def _per_period_sharpe(values: np.ndarray) -> float:
    """Return the non-annualised Sharpe ratio of validated returns."""
    if not has_variation(values):
        raise ValueError("returns must vary for a Sharpe ratio to exist")
    return float(np.mean(values) / np.std(values, ddof=1))


def _moments(values: np.ndarray) -> tuple[float, float]:
    """Return the skewness and raw kurtosis (population moments)."""
    centred = values - values.mean()
    variance = float(np.mean(centred**2))
    skewness = float(np.mean(centred**3) / variance**1.5)
    kurtosis = float(np.mean(centred**4) / variance**2)
    return skewness, kurtosis


def sharpe_ratio(
    returns: np.ndarray,
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> float:
    """Return the annualised Sharpe ratio of daily returns.

    Raises:
        ValueError: If the returns are invalid or do not vary.
    """
    values = _validated_returns(returns)
    periods = _validated_periods(periods_per_year)
    return _per_period_sharpe(values) * math.sqrt(periods)


def cumulative_return(returns: np.ndarray) -> float:
    """Return the compounded return of daily simple returns, as a fraction.

    This is prod(1 + r) - 1, computed through log returns, so a 92-day slice
    is reported as what was actually earned rather than as an annualised rate.

    Raises:
        ValueError: If the returns are invalid or any is -100% or worse.
    """
    values = _validated_returns(returns)
    if (values <= -1).any():
        raise ValueError("returns must be above -100%")
    return float(np.expm1(np.log1p(values).sum()))


def _variance_factor(values: np.ndarray, per_period_sharpe: float) -> float:
    """Return 1 - skew * SR + (kurtosis - 1) / 4 * SR**2 for per-period SR.

    This is the factor by which non-normality scales the variance of the
    estimated Sharpe ratio (Mertens 2002); it equals 1 + SR**2 / 2 for
    normal returns. It is never negative for a real distribution.
    """
    skewness, kurtosis = _moments(values)
    factor = (
        1.0
        - skewness * per_period_sharpe
        + (kurtosis - 1.0) / 4.0 * per_period_sharpe**2
    )
    if factor <= 0:
        raise ValueError("the Sharpe variance factor must be positive")
    return factor


def sharpe_standard_error(
    returns: np.ndarray,
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> float:
    """Return the asymptotic standard error of the annualised Sharpe ratio.

    The per-period variance is (1 - skew * SR + (kurtosis - 1) / 4 * SR**2)
    / (n - 1), which allows for skewed, fat-tailed returns (Mertens 2002); for
    normal returns it is (1 + SR**2 / 2) / n, Lo's (2002) result. The
    annualised standard error is the per-period one times sqrt(periods).

    Raises:
        ValueError: If the returns are invalid or do not vary.
    """
    values = _validated_returns(returns)
    periods = _validated_periods(periods_per_year)
    per_period = _per_period_sharpe(values)
    variance = _variance_factor(values, per_period) / (values.size - 1)
    return math.sqrt(variance * periods)


def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    benchmark_sharpe: float = 0.0,
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> float:
    """Return the probability that the true Sharpe ratio exceeds a benchmark.

    This is Bailey and Lopez de Prado's PSR: the normal CDF of
    (SR - benchmark) * sqrt(n - 1) / sqrt(1 - skew * SR + (kurtosis - 1) / 4
    * SR**2), with per-period Sharpe ratios. benchmark_sharpe is annualised
    and defaults to 0. With the benchmark at the estimate itself the result
    is exactly 0.5.

    Raises:
        ValueError: If the returns are invalid or do not vary, or the
            benchmark is not finite.
    """
    values = _validated_returns(returns)
    periods = _validated_periods(periods_per_year)
    if not math.isfinite(benchmark_sharpe):
        raise ValueError("benchmark_sharpe must be finite")
    per_period = _per_period_sharpe(values)
    benchmark = benchmark_sharpe / math.sqrt(periods)
    factor = _variance_factor(values, per_period)
    z = (
        (per_period - benchmark)
        * math.sqrt(values.size - 1)
        / math.sqrt(factor)
    )
    return float(_STANDARD_NORMAL.cdf(z))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Return the Sharpe ratio expected from the best of n_trials by luck.

    With n_trials independent trials whose true Sharpe ratio is zero and
    whose estimates have variance sharpe_variance, the expected maximum is
    sqrt(variance) * ((1 - g) * z(1 - 1 / N) + g * z(1 - 1 / (N * e))), where
    z is the standard normal quantile and g the Euler-Mascheroni constant
    (Bailey and Lopez de Prado 2014). The result is in the same units as the
    square root of sharpe_variance. One trial gives 0.

    Raises:
        ValueError: If n_trials is not a positive int or the variance is
            negative or not finite.
    """
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if not math.isfinite(sharpe_variance) or sharpe_variance < 0:
        raise ValueError("sharpe_variance must be finite and non-negative")
    if n_trials == 1:
        return 0.0
    quantile = (1.0 - EULER_GAMMA) * _STANDARD_NORMAL.inv_cdf(
        1.0 - 1.0 / n_trials
    ) + EULER_GAMMA * _STANDARD_NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(sharpe_variance) * quantile)


def deflated_sharpe_ratio(
    returns: np.ndarray,
    trial_sharpes: np.ndarray,
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> float:
    """Return the PSR against the best Sharpe ratio expected from the trials.

    The benchmark is expected_max_sharpe of the trials (using the sample
    variance of their per-period Sharpe ratios), so more trials, or more
    spread among them, raise the bar. Above 0.95 meets the Evaluation
    Plan's H1b threshold.

    Args:
        returns: Daily returns of the selected strategy.
        trial_sharpes: Annualised Sharpe ratio of every trial run, the
            selected one included.

    Raises:
        ValueError: If there are fewer than two finite trial Sharpe ratios,
            or the returns are invalid or do not vary.
    """
    periods = _validated_periods(periods_per_year)
    sharpes = np.asarray(trial_sharpes, dtype=float)
    if sharpes.ndim != 1 or sharpes.size < 2:
        raise ValueError("trial_sharpes must hold at least two values")
    if not np.isfinite(sharpes).all():
        raise ValueError("trial_sharpes must be finite")
    per_period = sharpes / math.sqrt(periods)
    benchmark = expected_max_sharpe(
        int(sharpes.size), float(np.var(per_period, ddof=1))
    )
    return probabilistic_sharpe_ratio(
        returns,
        benchmark * math.sqrt(periods),
        periods_per_year=periods,
    )


def default_block_length(n_obs: int) -> int:
    """Return the block length used when none is chosen: round(n ** (1/3)).

    A rule of thumb for weakly dependent series (about 5 for the 92-day
    validation slice). Daily crypto returns are close to uncorrelated, so the
    result is not sensitive to it; pass an explicit length to override it.
    """
    if type(n_obs) is not int or n_obs < 1:
        raise ValueError("n_obs must be a positive integer")
    return max(1, round(n_obs ** (1 / 3)))


def circular_block_indices(
    n_obs: int, n_boot: int, block_length: int, rng: np.random.Generator
) -> np.ndarray:
    """Return an (n_obs, n_boot) array of circular-block-bootstrap indices.

    Each column concatenates blocks of block_length consecutive indices, each
    starting at a uniformly random position and wrapping past the end, cut to
    n_obs rows. Shared by every bootstrap in the project, so they resample
    in the same way.
    """
    n_blocks = -(-n_obs // block_length)
    starts = rng.integers(0, n_obs, size=(n_blocks, 1, n_boot))
    offsets = np.arange(block_length).reshape(1, block_length, 1)
    indices = (starts + offsets) % n_obs
    return indices.reshape(n_blocks * block_length, n_boot)[:n_obs]


def resampling_generator(
    n_obs: int, block_length: int, n_boot: int, seed: int
) -> np.random.Generator:
    """Check the resampling settings and return the seeded generator.

    Raises:
        ValueError: If block_length is not an int from 1 to n_obs, n_boot is
            not a positive int or seed is not a non-negative int.
    """
    if type(block_length) is not int or not 1 <= block_length <= n_obs:
        raise ValueError("block_length must be an integer from 1 to n_obs")
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return np.random.default_rng(seed)


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Return Holm-Bonferroni adjusted p-values, in the input order.

    The k-th smallest of m p-values (k from 1) is multiplied by m - k + 1,
    a running maximum keeps the original order, and values are capped at 1.
    Rejecting those below alpha controls the family-wise error rate at
    alpha, as the Evaluation Plan requires across baselines.

    Raises:
        ValueError: If p_values is empty, not 1D, or outside [0, 1].
    """
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("p_values must be a non-empty 1D array")
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError("p_values must be between 0 and 1")
    order = np.argsort(values, kind="stable")
    scaled = values[order] * (values.size - np.arange(values.size))
    adjusted = np.minimum(1.0, np.maximum.accumulate(scaled))
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def bootstrap_sharpe_interval(
    returns: np.ndarray,
    *,
    block_length: int,
    seed: int,
    n_boot: int = 2000,
    confidence: float = 0.95,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> tuple[float, float]:
    """Return a percentile interval for the annualised Sharpe ratio.

    The returns are resampled with a circular block bootstrap (see
    circular_block_indices) and the central confidence share of the
    resampled Sharpe ratios is returned as (low, high). Resamples without
    variation are ignored.

    Raises:
        ValueError: If the returns are invalid or do not vary, the
            resampling settings are invalid, or confidence is not in (0, 1).
    """
    values = _validated_returns(returns)
    periods = _validated_periods(periods_per_year)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if not has_variation(values):
        raise ValueError("returns must vary for a Sharpe ratio to exist")
    rng = resampling_generator(values.size, block_length, n_boot, seed)
    resampled = values[
        circular_block_indices(values.size, n_boot, block_length, rng)
    ]
    spread = resampled.std(axis=0, ddof=1)
    noise = 8 * np.finfo(float).eps * np.abs(resampled).max(axis=0)
    usable = spread > noise
    sharpes = (
        resampled[:, usable].mean(axis=0) / spread[usable] * math.sqrt(periods)
    )
    tail = (1.0 - confidence) / 2.0
    low, high = np.percentile(sharpes, [100 * tail, 100 * (1.0 - tail)])
    return float(low), float(high)


@dataclass(frozen=True)
class SharpeDifferenceTest:
    """Result of the Ledoit-Wolf test of SR_a - SR_b = 0.

    difference and standard_error are annualised; statistic is their unit-free
    ratio; p_value is the bootstrap p-value (never exactly 0, at least
    1 / (n_boot + 1)). block_length and n_boot record the resampling used;
    alternative is "two-sided" or "greater" (SR_a > SR_b, as in H1).
    """

    difference: float
    standard_error: float
    statistic: float
    p_value: float
    block_length: int
    n_boot: int
    alternative: Alternative = "two-sided"


def _difference_standard_error(
    x: np.ndarray, y: np.ndarray, block_length: int
) -> np.ndarray:
    """Return the standard error of SR_x - SR_y for each column pair.

    x and y have shape (n_obs, n_series) and each column pair is one series
    (one bootstrap replicate, or a single column for the sample). This is the
    delta-method standard error of Ledoit and Wolf (2008): the gradient of
    the Sharpe difference in the means and second moments, and a covariance
    estimate of the centred moment series that is the plain covariance for
    block_length 1 and otherwise the mean outer product of scaled block
    means (the trailing n_obs mod block_length rows are dropped).
    """
    n_obs = x.shape[0]
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    second_x, second_y = (x**2).mean(axis=0), (y**2).mean(axis=0)
    variance_x = second_x - mean_x**2
    variance_y = second_y - mean_y**2
    gradient = np.stack(
        [
            second_x / variance_x**1.5,
            -second_y / variance_y**1.5,
            -0.5 * mean_x / variance_x**1.5,
            0.5 * mean_y / variance_y**1.5,
        ]
    )
    moments = np.stack(
        [x - mean_x, y - mean_y, x**2 - second_x, y**2 - second_y], axis=1
    )
    if block_length == 1:
        psi = np.einsum("tin,tjn->nij", moments, moments) / (n_obs - 1)
    else:
        n_blocks = n_obs // block_length
        blocks = moments[: n_blocks * block_length].reshape(
            n_blocks, block_length, 4, -1
        )
        zeta = math.sqrt(block_length) * blocks.mean(axis=1)
        psi = np.einsum("lin,ljn->nij", zeta, zeta) / n_blocks
    return np.sqrt(np.einsum("in,nij,jn->n", gradient, psi, gradient) / n_obs)


def _sharpe_difference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the per-period Sharpe difference of each column pair (ddof 1)."""
    return x.mean(axis=0) / x.std(axis=0, ddof=1) - y.mean(axis=0) / y.std(
        axis=0, ddof=1
    )


def sharpe_difference_test(
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    *,
    block_length: int,
    seed: int,
    n_boot: int = 999,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
    alternative: Alternative = "two-sided",
) -> SharpeDifferenceTest:
    """Test whether two strategies have equal Sharpe ratios (Ledoit-Wolf).

    The statistic is (SR_a - SR_b) over its delta-method standard error.
    Its null distribution comes from a studentised circular block bootstrap
    of the paired returns: each resample contributes
    SR*_a - SR*_b - (SR_a - SR_b) over that resample's standard error.
    The two-sided p-value is (1 + resamples whose absolute value is at least
    the observed |statistic|) / (n_boot + 1). This is the published
    algorithm (Ledoit and Wolf 2008, ratio form). With alternative
    "greater" (H1: SR_a exceeds SR_b) the p-value counts resamples at least
    as large as the signed statistic instead; the Evaluation Plan's H1
    applies it with Holm correction across baselines.

    Args:
        returns_a: Daily returns of the first strategy.
        returns_b: Daily returns of the second, on the same days.

    Raises:
        ValueError: If the series are invalid, differ in length or do not
            vary, the resampling settings are invalid, alternative is
            unknown, or the Sharpe ratios differ but the difference has no
            standard error.
    """
    if alternative not in ("two-sided", "greater"):
        raise ValueError("alternative must be 'two-sided' or 'greater'")
    first = _validated_returns(returns_a)
    second = _validated_returns(returns_b)
    periods = _validated_periods(periods_per_year)
    if first.size != second.size:
        raise ValueError("returns must cover the same days")
    for values in (first, second):
        if not has_variation(values):
            raise ValueError("returns must vary for a Sharpe ratio to exist")
    rng = resampling_generator(first.size, block_length, n_boot, seed)

    x, y = first[:, None], second[:, None]
    observed = float(_sharpe_difference(x, y)[0])
    standard_error = float(_difference_standard_error(x, y, block_length)[0])
    scale = math.sqrt(periods)
    if observed == 0.0:
        # The observed statistic is 0, so every resample is at least as
        # extreme in the two-sided test and p is 1 (identical series also
        # have a standard error of 0, which would make the statistic
        # 0 / 0). One-sided, no difference is no evidence either: p is 1.
        return SharpeDifferenceTest(
            difference=0.0,
            standard_error=standard_error * scale,
            statistic=0.0,
            p_value=1.0,
            block_length=block_length,
            n_boot=n_boot,
            alternative=alternative,
        )
    if standard_error == 0.0:
        raise ValueError("the Sharpe difference has no standard error")
    statistic = observed / standard_error

    indices = circular_block_indices(first.size, n_boot, block_length, rng)
    resampled_x, resampled_y = first[indices], second[indices]
    resampled_error = _difference_standard_error(
        resampled_x, resampled_y, block_length
    )
    resampled_statistic = (
        _sharpe_difference(resampled_x, resampled_y) - observed
    ) / resampled_error
    if alternative == "greater":
        exceedances = int(np.sum(resampled_statistic >= statistic))
    else:
        exceedances = int(
            np.sum(np.abs(resampled_statistic) >= abs(statistic))
        )
    return SharpeDifferenceTest(
        difference=observed * scale,
        standard_error=standard_error * scale,
        statistic=statistic,
        p_value=(exceedances + 1) / (n_boot + 1),
        block_length=block_length,
        n_boot=n_boot,
        alternative=alternative,
    )


def minimum_detectable_difference(
    standard_error: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    alternative: Alternative = "greater",
    comparisons: int = 1,
) -> float:
    """Return the smallest true Sharpe difference detected with this power.

    For a test statistic that is approximately normal with the given
    standard error, the minimum detectable difference is
    (z(1 - a) + z(power)) * standard_error, where a is alpha / comparisons
    for a one-sided test and alpha / (2 * comparisons) for a two-sided one.
    Dividing alpha by the number of comparisons is Holm's threshold for the
    smallest p-value, so the result is the edge needed to pass Holm
    correction against every baseline in the worst case. It is in the units
    of standard_error (annualised Sharpe for this module).

    Raises:
        ValueError: For a non-positive or non-finite standard error, alpha
            or power outside (0, 1), an unknown alternative or a
            non-positive comparison count.
    """
    if not math.isfinite(standard_error) or standard_error <= 0:
        raise ValueError("standard_error must be positive and finite")
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be between 0 and 1")
    if alternative not in ("two-sided", "greater"):
        raise ValueError("alternative must be 'two-sided' or 'greater'")
    if type(comparisons) is not int or comparisons < 1:
        raise ValueError("comparisons must be a positive integer")
    tail = alpha / comparisons
    if alternative == "two-sided":
        tail /= 2
    z_alpha = _STANDARD_NORMAL.inv_cdf(1 - tail)
    z_power = _STANDARD_NORMAL.inv_cdf(power)
    return float((z_alpha + z_power) * standard_error)


def rescaled_standard_error(
    standard_error: float, observed_days: int, target_days: int
) -> float:
    """Return a Sharpe standard error rescaled to another sample length.

    The asymptotic standard error shrinks with the square root of the
    number of observations, so an estimate from observed_days predicts the
    error over target_days as standard_error * sqrt(observed / target). Use
    it to plan, not to report: it assumes the return process does not
    change between the two periods.

    Raises:
        ValueError: For a non-positive or non-finite standard error or
            non-positive day counts.
    """
    if not math.isfinite(standard_error) or standard_error <= 0:
        raise ValueError("standard_error must be positive and finite")
    for days in (observed_days, target_days):
        if type(days) is not int or days < 1:
            raise ValueError("day counts must be positive integers")
    return float(standard_error * math.sqrt(observed_days / target_days))
