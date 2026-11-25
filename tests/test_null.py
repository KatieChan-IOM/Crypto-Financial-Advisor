"""Tests for the random-policy null that places a policy among coin flips."""

from __future__ import annotations

import numpy as np
import pytest

from advisor.training import null as null_module
from advisor.training.null import (
    NULL_DRAWS,
    _mid_rank,
    _percentiles,
    matched_switch_probability,
    random_policy_null,
)
from tests.test_train_ppo import _small_config, _synthetic_training_data


def test_percentiles_are_keyed_and_empty_input_gives_nothing():
    """Percentiles are labelled p05 to p95; no values give an empty mapping."""
    values = np.arange(101.0)

    assert _percentiles(values) == {
        "p05": 5.0,
        "p25": 25.0,
        "p50": 50.0,
        "p75": 75.0,
        "p95": 95.0,
    }
    assert _percentiles(np.array([])) == {}


def test_mid_rank_counts_ties_as_half():
    """The rank is the share below the reference plus half the share tied.

    Of four values, one is below 2.0 and one equals it: 0.25 + 0.125.
    """
    values = np.array([1.0, 2.0, 3.0, 4.0])

    assert _mid_rank(values, 2.0) == pytest.approx(0.375)
    assert _mid_rank(values, 10.0) == 1.0
    assert _mid_rank(values, -10.0) == 0.0
    with pytest.raises(ValueError, match="must not be empty"):
        _mid_rank(np.array([]), 1.0)


@pytest.mark.parametrize(
    ("actions", "expected"),
    [
        # One change in three transitions: 1/3 changed, so p = 1/3 * 4/3.
        ([0, 0, 1, 1], 4 / 9),
        # Every day changes: more than a uniform draw ever does, so capped.
        ([0, 1, 2, 3], 1.0),
        ([2, 2, 2, 2], 0.0),
    ],
)
def test_matched_switch_probability_reproduces_the_policys_change_rate(
    actions, expected
):
    """A fresh uniform draw changes the action 3 times in 4: p = share * 4/3.

    The result is capped at 1, the most a random policy can switch.
    """
    assert matched_switch_probability(np.array(actions)) == pytest.approx(
        expected
    )


def test_matched_switch_probability_needs_two_actions():
    """One action gives no transition to measure."""
    with pytest.raises(ValueError, match="at least two actions"):
        matched_switch_probability(np.array([1]))


def test_null_summarises_random_policies_and_ranks_the_policy():
    """The null reports percentiles and where a policy falls among the draws.

    A policy that does better than every random draw ranks 1.0 and one that
    does worse than all of them 0.0. The result repeats exactly (fixed seed)
    and records the settings it was run with.
    """
    config = _small_config()
    data = _synthetic_training_data()

    best = random_policy_null(config, data, 1e6, 1e6, switch_probability=1.0)
    worst = random_policy_null(
        config, data, -1e6, -1.0, switch_probability=0.5
    )
    undefined = random_policy_null(
        config, data, None, 0.0, switch_probability=1.0
    )

    assert best.draws == NULL_DRAWS
    assert best.switch_probability == 1.0
    assert set(best.cumulative_return_percentiles) == {
        "p05",
        "p25",
        "p50",
        "p75",
        "p95",
    }
    assert (
        best.cumulative_return_percentiles["p05"]
        <= best.cumulative_return_percentiles["p95"]
    )
    assert best.policy_sharpe_rank == 1.0
    assert best.policy_cumulative_return_rank == 1.0
    assert worst.switch_probability == 0.5
    assert worst.policy_sharpe_rank == 0.0
    assert worst.policy_cumulative_return_rank == 0.0
    assert undefined.policy_sharpe_rank is None
    assert 0.0 <= undefined.policy_cumulative_return_rank <= 1.0
    # Holding more often means less trading.
    assert worst.turnover_percentiles["p50"] < best.turnover_percentiles["p50"]
    assert (
        random_policy_null(config, data, 1e6, 1e6, switch_probability=1.0)
        == best
    )


def test_draws_without_variation_are_left_out_of_the_sharpe_distribution(
    monkeypatch,
):
    """When no random draw has a Sharpe ratio, its distribution is empty.

    With a switching probability of 0 and few steps a draw can sit in cash
    the whole time; here every draw is forced to, so the Sharpe percentiles
    are empty and no Sharpe rank can be given.
    """
    config = _small_config()
    data = _synthetic_training_data()
    real_draws = null_module.random_policy_draws

    def idle_draws(*args, **kwargs):
        """Return the real draws with every draw forced to stay in cash."""
        drawn = real_draws(*args, **kwargs)
        zeros = np.zeros_like(drawn.daily_returns)
        return type(drawn)(
            actions=np.zeros_like(drawn.actions),
            daily_returns=zeros,
            turnover=zeros,
            costs=zeros,
            weights=np.zeros_like(drawn.weights),
        )

    monkeypatch.setattr(null_module, "random_policy_draws", idle_draws)

    result = random_policy_null(config, data, 1.0, 0.1, switch_probability=1.0)

    assert result.sharpe_percentiles == {}
    assert result.policy_sharpe_rank is None
    assert result.cumulative_return_percentiles["p50"] == 0.0
