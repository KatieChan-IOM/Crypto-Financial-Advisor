"""Signal-existence statistics: autocorrelation and rank IC of a feature.

Before asking whether a learner can profit from a feature set, ask whether
the features carry any signal about the next return at all. A reinforcement
learner given no signal can only overfit, and a learner given a signal that is
too weak to survive costs will look the same. These functions measure the
simple linear and monotone relationships, with uncertainty, so that "the
policy learned nothing" can be told apart from "there was nothing to learn".

Conventions: inputs are 1D float arrays aligned in time and oldest first; the
information coefficient (IC) is the Spearman rank correlation between a
feature at the close of day t and the return from that close to the next
(known only afterwards). Intervals come from the project's seeded circular
block bootstrap, which keeps the serial dependence of overlapping features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from advisor.eval.stats import circular_block_indices, resampling_generator

# 95% of a standard normal lies within this many standard errors of zero.
_NORMAL_95 = 1.96


def _validated_pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return x and y as finite 1D float arrays of one length of at least 3."""
    first = np.asarray(x, dtype=float)
    second = np.asarray(y, dtype=float)
    if first.ndim != 1 or second.ndim != 1 or first.size != second.size:
        raise ValueError("x and y must be 1D arrays of the same length")
    if first.size < 3:
        raise ValueError("at least three observations are needed")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("x and y must be finite")
    return first, second


def autocorrelation(values: np.ndarray, lag: int) -> float:
    """Return the sample autocorrelation of values at a positive lag.

    The usual estimator: the lagged cross-product of deviations from the mean
    over the total sum of squared deviations.

    Raises:
        ValueError: If values is not a finite 1D array longer than the lag,
            the lag is not a positive int, or the values are constant.
    """
    series = np.asarray(values, dtype=float)
    if series.ndim != 1 or not np.isfinite(series).all():
        raise ValueError("values must be a finite 1D array")
    if type(lag) is not int or not 1 <= lag < series.size:
        raise ValueError("lag must be a positive integer below len(values)")
    centred = series - series.mean()
    total = float(np.sum(centred**2))
    if total == 0.0:
        raise ValueError("values must vary")
    return float(np.sum(centred[lag:] * centred[:-lag]) / total)


def autocorrelation_band(n_obs: int) -> float:
    """Return the 95% band around zero for autocorrelations of white noise.

    About 1.96 / sqrt(n): an autocorrelation inside the band is consistent
    with no serial dependence at all.

    Raises:
        ValueError: If n_obs is not a positive int.
    """
    if type(n_obs) is not int or n_obs < 1:
        raise ValueError("n_obs must be a positive integer")
    return _NORMAL_95 / math.sqrt(n_obs)


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Return the Spearman rank correlation of x and y (ties share ranks).

    Raises:
        ValueError: If the inputs are invalid or either is constant.
    """
    first, second = _validated_pair(x, y)
    ranks = pd.DataFrame({"x": first, "y": second}).rank()
    result = ranks["x"].corr(ranks["y"])
    if not math.isfinite(result):
        raise ValueError("x and y must both vary")
    return float(result)


@dataclass(frozen=True)
class RankIC:
    """A rank information coefficient and its bootstrap uncertainty.

    ic is the Spearman correlation between a feature and the next return;
    standard_error is the standard deviation of the bootstrapped values;
    ci_low and ci_high are their central percentile interval; p_value is the
    two-sided normal p-value of ic over standard_error (approximate; it is
    not corrected for testing several features).
    """

    ic: float
    standard_error: float
    ci_low: float
    ci_high: float
    p_value: float


def rank_ic(
    feature: np.ndarray,
    forward_returns: np.ndarray,
    *,
    block_length: int,
    seed: int,
    n_boot: int = 999,
    confidence: float = 0.95,
) -> RankIC:
    """Return the rank IC of feature against forward_returns with a bootstrap.

    Pairs (feature at t, return after t) are resampled in circular blocks and
    the correlation of ranks is recomputed on each resample.

    Raises:
        ValueError: If the inputs are invalid or constant, the resampling
            settings are invalid or confidence is not in (0, 1).
    """
    first, second = _validated_pair(feature, forward_returns)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    observed = rank_correlation(first, second)
    rng = resampling_generator(first.size, block_length, n_boot, seed)
    indices = circular_block_indices(first.size, n_boot, block_length, rng)
    ranks_x = pd.DataFrame(first[indices]).rank(axis=0).to_numpy()
    ranks_y = pd.DataFrame(second[indices]).rank(axis=0).to_numpy()
    centred_x = ranks_x - ranks_x.mean(axis=0)
    centred_y = ranks_y - ranks_y.mean(axis=0)
    denominator = np.sqrt(
        np.sum(centred_x**2, axis=0) * np.sum(centred_y**2, axis=0)
    )
    usable = denominator > 0
    correlations = (
        np.sum(centred_x[:, usable] * centred_y[:, usable], axis=0)
        / denominator[usable]
    )
    standard_error = float(np.std(correlations, ddof=1))
    tail = (1.0 - confidence) / 2.0
    low, high = np.percentile(correlations, [100 * tail, 100 * (1.0 - tail)])
    z = observed / standard_error if standard_error > 0 else math.inf
    return RankIC(
        ic=observed,
        standard_error=standard_error,
        ci_low=float(low),
        ci_high=float(high),
        p_value=2.0 * (1.0 - NormalDist().cdf(abs(z))),
    )
