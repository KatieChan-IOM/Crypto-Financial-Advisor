import math

import numpy as np
import pytest

from advisor.eval import calculate_metrics


def test_metrics_match_hand_calculated_daily_results() -> None:
    returns = np.array([0.02, -0.01])
    weights = np.array([[1.0, 0.0], [0.0, 0.0]])

    metrics = calculate_metrics(
        returns,
        np.array([0.5, 0.2]),
        np.array([0.001, 0.0003]),
        weights,
    )

    mean = 0.005
    sample_deviation = math.sqrt(0.00045)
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
    with pytest.raises(ValueError, match="same number of days"):
        calculate_metrics(
            np.array([0.01, 0.02]),
            np.zeros(1),
            np.zeros(2),
            np.zeros((2, 2)),
        )
