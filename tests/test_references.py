"""Tests for the reference strategies and cost scenarios of a run."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from advisor.training.references import (
    baseline_frames,
    cost_scenarios,
    evaluate_baselines,
    evaluate_cost_scenarios,
)
from tests.test_train_ppo import _small_config, _synthetic_training_data

SCENARIOS = [
    "fee_only",
    "fixed_bps",
    "fixed_bps_doubled",
    "corwin_schultz",
    "corwin_schultz_daily",
]


class _TradeEveryDay:
    """A policy that flips between BTC and cash every day.

    It reads only the weights in the observation (cash goes to BTC and
    anything else goes to cash), so it holds no state and plays the same
    actions in every rollout.
    """

    num_timesteps = 0

    def predict(self, observation, *, deterministic=False):
        """Return BTC when the portfolio is mostly cash, else cash."""
        return np.array(1 if observation[-3] > 0.5 else 0), None


def test_the_scenarios_change_only_slippage():
    """Each scenario is the config with a different slippage and nothing else.

    Fixed slippage is the config's own (and twice it for the stress), and the
    two Corwin-Schultz scenarios differ in their averaging window; the fee,
    fill delay, reward and seed are untouched.
    """
    config = replace(
        _small_config(), slippage_model="fixed_bps", slippage_bps=3.0
    )

    scenarios = cost_scenarios(config)

    assert list(scenarios) == SCENARIOS
    assert scenarios["fee_only"].slippage_model == "none"
    assert scenarios["fixed_bps"].slippage_bps == 3.0
    assert scenarios["fixed_bps_doubled"].slippage_bps == 6.0
    assert (
        scenarios["corwin_schultz"].slippage_window == config.slippage_window
    )
    assert scenarios["corwin_schultz_daily"].slippage_window == 1
    for variant in scenarios.values():
        assert (
            replace(
                variant,
                slippage_model=config.slippage_model,
                slippage_bps=config.slippage_bps,
                slippage_window=config.slippage_window,
            )
            == config
        )


def test_more_slippage_costs_the_policy_and_every_reference_more():
    """Costs rise with the assumed slippage for the policy and references.

    A policy that trades every day pays more under doubled fixed slippage than
    under fixed, and more under fixed than under fees alone; the references
    that trade (buy-and-hold enters once) pay the same ordering, and cash never
    pays anything. The policy is replayed, so its actions do not change.
    """
    config = replace(
        _small_config(), slippage_model="fixed_bps", slippage_bps=10.0
    )
    data = _synthetic_training_data()

    results = evaluate_cost_scenarios(_TradeEveryDay(), config, data)

    assert list(results) == SCENARIOS
    costs = {name: results[name].policy.total_costs for name in results}
    assert costs["fee_only"] < costs["fixed_bps"] < costs["fixed_bps_doubled"]
    turnover = {name: results[name].policy.turnover for name in results}
    assert len(set(turnover.values())) == 1
    for reference in ("buy_and_hold_btc", "equal_weight_btc_eth"):
        reference_costs = [
            results[name].baselines[reference].total_costs
            for name in ("fee_only", "fixed_bps", "fixed_bps_doubled")
        ]
        assert reference_costs[0] < reference_costs[1] < reference_costs[2]
    assert all(
        result.baselines["cash"].total_costs == 0.0
        for result in results.values()
    )


def test_the_primary_scenario_reproduces_the_runs_own_numbers():
    """Under the config's own slippage the scenario equals the plain run.

    The fixed_bps scenario of a fixed_bps config must give exactly the
    references evaluate_baselines reports, so the scenario table and the main
    table agree.
    """
    config = replace(
        _small_config(), slippage_model="fixed_bps", slippage_bps=10.0
    )
    data = _synthetic_training_data()

    results = evaluate_cost_scenarios(_TradeEveryDay(), config, data)

    assert results["fixed_bps"].baselines == evaluate_baselines(config, data)
    assert set(baseline_frames(config, data)) == set(
        results["fixed_bps"].baselines
    )


def test_a_scenario_that_cannot_be_priced_is_an_error():
    """A market too short for the Corwin-Schultz window is reported.

    The scenarios are not skipped silently: with a window longer than the
    warm-up data the cost model cannot be evaluated, which is an error.
    """
    config = replace(_small_config(), slippage_window=30)

    with pytest.raises(ValueError, match="slippage rates are undefined"):
        evaluate_cost_scenarios(
            _TradeEveryDay(), config, _synthetic_training_data()
        )
