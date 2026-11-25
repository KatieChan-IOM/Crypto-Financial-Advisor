"""Performance metrics: hand-worked values, annualisation and input guards."""

import math

import numpy as np
import pytest

from advisor.eval import calculate_metrics


def test_metrics_match_hand_calculated_daily_results() -> None:
    """Every metric on a two-day run matches its hand-worked value.

    Covers geometric return, Sharpe (sample std), Sortino (downside RMS over
    all days), max drawdown, turnover, costs and time in market.
    """
    returns = np.array([0.02, -0.01])
    weights = np.array([[1.0, 0.0], [0.0, 0.0]])

    metrics = calculate_metrics(
        returns,
        np.array([0.5, 0.2]),
        np.array([0.001, 0.0003]),
        weights,
    )

    mean = 0.005
    # Deviations are +/-0.015, so the sample variance is 2 * 0.015**2 / 1.
    sample_deviation = math.sqrt(0.00045)
    # Only the -0.01 day is downside: (0 + 0.01**2) / 2 over both days.
    downside_deviation = math.sqrt(0.00005)
    assert metrics.annualized_return == pytest.approx(
        (1.02 * 0.99) ** (365 / 2) - 1
    )
    assert metrics.sharpe == pytest.approx(
        mean / sample_deviation * math.sqrt(365)
    )
    assert metrics.sortino == pytest.approx(
        mean / downside_deviation * math.sqrt(365)
    )
    assert metrics.max_drawdown == pytest.approx(1.0098 / 1.02 - 1)
    assert metrics.turnover == pytest.approx(0.7)
    assert metrics.total_costs == pytest.approx(0.0013)
    assert metrics.time_in_market == pytest.approx(0.5)


def test_undefined_ratios_are_none_for_constant_positive_returns() -> None:
    """Constant positive returns leave Sharpe and Sortino undefined (None).

    The ratios are undefined here, not infinite; an all-cash run has zero
    time in market.
    """
    metrics = calculate_metrics(
        np.array([0.01, 0.01]),
        np.zeros(2),
        np.zeros(2),
        np.zeros((2, 2)),
    )

    assert metrics.sharpe is None
    assert metrics.sortino is None
    assert metrics.time_in_market == 0.0


def test_metrics_reject_misaligned_inputs() -> None:
    """Series covering a different number of days are rejected, not trimmed."""
    with pytest.raises(ValueError, match="same number of days"):
        calculate_metrics(
            np.array([0.01, 0.02]),
            np.zeros(1),
            np.zeros(2),
            np.zeros((2, 2)),
        )


def _inputs(returns=(0.01, -0.02), **overrides):
    """Valid metric inputs for two assets, with some fields overridden."""
    days = len(returns)
    inputs = {
        "daily_returns": np.array(returns, dtype=float),
        "turnover": np.zeros(days),
        "costs": np.zeros(days),
        "risky_weights": np.full((days, 2), 0.25),
    }
    inputs.update(overrides)
    return inputs


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"daily_returns": np.array([])}, "non-empty 1D"),
        ({"daily_returns": np.array([[0.01, 0.02]])}, "non-empty 1D"),
        ({"turnover": np.zeros((2, 1))}, "same number of days"),
        ({"risky_weights": np.zeros(2)}, "same number of days"),
        ({"risky_weights": np.zeros((3, 2))}, "same number of days"),
        ({"daily_returns": np.array([0.01, -1.0])}, "valid bounds"),
        ({"daily_returns": np.array([0.01, np.nan])}, "valid bounds"),
        ({"turnover": np.array([0.0, -0.1])}, "valid bounds"),
        ({"costs": np.array([np.inf, 0.0])}, "valid bounds"),
        ({"costs": np.array([0.0, -0.001])}, "valid bounds"),
        (
            {"risky_weights": np.array([[0.5, 0.5], [-0.1, 0.5]])},
            "valid bounds",
        ),
        (
            {"risky_weights": np.array([[0.6, 0.6], [0.0, 0.0]])},
            "valid bounds",
        ),
        ({"risky_weights": np.array([[np.nan, 0.5], [0.0, 0.0]])}, "bounds"),
    ],
)
def test_metrics_reject_invalid_inputs(overrides, message) -> None:
    """Each malformed field raises ValueError with the expected message.

    The parameter axis is the field overridden in _inputs: wrong shape or
    length, or values that are NaN, infinite, out of range or over-allocated.
    """
    with pytest.raises(ValueError, match=message):
        calculate_metrics(**_inputs(**overrides))


@pytest.mark.parametrize("periods", [0, -365, 365.0, True])
def test_metrics_reject_invalid_periods_per_year(periods) -> None:
    """Non-positive, float and boolean periods_per_year are rejected.

    The parameter axis is the bad value: zero, negative, 365.0 and True.
    """
    with pytest.raises(ValueError, match="periods_per_year"):
        calculate_metrics(**_inputs(), periods_per_year=periods)


def test_periods_per_year_rescales_annualisation() -> None:
    """Using 52 periods a year rescales annualised return and Sharpe to match.

    The default 365-day year must not be hard-wired into the formulas.
    """
    returns = np.array([0.02, -0.01, 0.03, 0.0])

    metrics = calculate_metrics(**_inputs(returns), periods_per_year=52)

    mean = returns.mean()
    assert metrics.annualized_return == pytest.approx(
        np.prod(1 + returns) ** (52 / 4) - 1
    )
    assert metrics.sharpe == pytest.approx(
        mean / returns.std(ddof=1) * math.sqrt(52)
    )


def test_drawdown_counts_a_first_day_loss_and_is_zero_when_always_rising():
    """A first-day loss is a drawdown from starting capital; a rise has none.

    Max drawdown is non-positive, so an always-rising run reports exactly 0.
    """
    # Equity starts at 1.0, so the peak before the first loss is the capital.
    fall = calculate_metrics(**_inputs((-0.1, 0.05)))
    rise = calculate_metrics(**_inputs((0.01, 0.02, 0.0)))

    assert fall.max_drawdown == pytest.approx(-0.1)
    assert rise.max_drawdown == 0.0


def test_a_single_day_has_no_sharpe_but_a_sortino_when_it_loses() -> None:
    """One losing day has no sample std, but a Sortino of -sqrt(365).

    The downside RMS is 0.02 over the one day, so the ratio is -1 per day.
    """
    metrics = calculate_metrics(**_inputs((-0.02,)))

    assert metrics.sharpe is None
    assert metrics.sortino == pytest.approx(-1.0 * math.sqrt(365))


@pytest.mark.parametrize("level", [0.1, 0.003, 0.01])
def test_constant_returns_have_no_sharpe_despite_float_noise(level) -> None:
    """Constant returns give no Sharpe or Sortino at any level, however noisy.

    The parameter axis is the constant daily return, chosen to expose float
    round-off in the standard deviation.
    """
    # The sample deviation of 30 identical returns can be ~1e-17 rather than
    # exactly zero, which used to give a Sharpe ratio near 1e17.
    metrics = calculate_metrics(**_inputs((level,) * 30))

    assert metrics.sharpe is None
    assert metrics.sortino is None
