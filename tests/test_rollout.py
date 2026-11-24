"""Policy rollouts and evaluation on small, hand-checkable episodes."""

from __future__ import annotations

import numpy as np
import pytest

from advisor.config import EnvSettings
from advisor.env import CryptoAllocEnv
from advisor.eval import calculate_metrics, evaluate_policy, rollout_policy
from tests.helpers import (
    daily_index,
    market_frame,
    ohlc,
    random_market,
    zero_features,
)

# Env actions: 0 cash, 1 all BTC, 2 all ETH, 3 half and half.
CASH, BTC, ETH, HALF = 0, 1, 2, 3


class ScriptedPolicy:
    """Plays a fixed list of actions and records what it was shown."""

    num_timesteps = 0

    def __init__(self, actions, wrap=np.array):
        self.actions = list(actions)
        self.wrap = wrap
        self.observations: list[np.ndarray] = []
        self.deterministic: list[bool] = []

    def predict(self, observation, *, deterministic=False):
        step = len(self.observations)
        self.observations.append(observation.copy())
        self.deterministic.append(deterministic)
        return self.wrap(self.actions[step]), None


def _env(market, episode_length, *, random_start=False, **settings):
    features = zero_features(daily_index(len(market) // 2))
    return CryptoAllocEnv(
        features,
        market,
        settings=EnvSettings(episode_length=episode_length, **settings),
        random_start=random_start,
    )


def _flat_market(days):
    price = np.full(days, 100.0)
    bars = ohlc(price, price)
    return market_frame(daily_index(days), bars, bars)


def _intraday_trend_market(days):
    """BTC gains 1% inside every day with no overnight gap; ETH is flat."""
    open_ = 100 * 1.01 ** np.arange(days)
    flat = np.full(days, 50.0)
    return market_frame(
        daily_index(days),
        ohlc(open_, open_ * 1.01),
        ohlc(flat, flat),
    )


def test_rollout_has_one_entry_per_step_and_sees_each_observation_first():
    actions = [BTC, BTC, HALF, CASH, ETH]
    policy = ScriptedPolicy(actions)
    env = _env(_flat_market(8), episode_length=5)

    rollout = rollout_policy(policy, env)

    assert rollout.daily_returns.shape == (5,)
    assert rollout.turnover.shape == (5,)
    assert rollout.costs.shape == (5,)
    assert rollout.weights.shape == (5, 2)
    assert rollout.observations.shape == (5, 15)
    np.testing.assert_array_equal(
        rollout.weights,
        [[1, 0], [1, 0], [0.5, 0.5], [0, 0], [0, 1]],
    )
    # Twelve zero features, then [cash, BTC, ETH] holdings *before* the
    # step's action: all cash, then the previous step's closing weights.
    np.testing.assert_array_equal(rollout.observations[:, :12], 0)
    np.testing.assert_array_equal(
        rollout.observations[:, 12:],
        [[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0.5, 0.5], [1, 0, 0]],
    )
    np.testing.assert_array_equal(
        rollout.observations, np.asarray(policy.observations)
    )
    assert policy.deterministic == [True] * 5


def test_costs_combine_fee_and_slippage_for_each_trade():
    policy = ScriptedPolicy([BTC, BTC, HALF, CASH, ETH])
    env = _env(
        _flat_market(8),
        episode_length=5,
        fee_rate=0.001,
        slippage_model="fixed_bps",
        slippage_bps=10.0,
    )

    rollout = rollout_policy(policy, env)

    # Every trade turns over exactly 1.0, paying a 0.1% fee plus 10 bps of
    # slippage on the weight traded; holding costs nothing.
    np.testing.assert_allclose(rollout.turnover, [1, 0, 1, 1, 1], atol=1e-12)
    np.testing.assert_allclose(
        rollout.costs, [0.002, 0, 0.002, 0.002, 0.002], atol=1e-12
    )
    # Prices are flat, so the only return is the cost.
    np.testing.assert_allclose(rollout.daily_returns, -rollout.costs)


def test_returns_and_metrics_match_hand_calculated_episode():
    actions = [BTC, BTC, ETH, CASH]
    env = _env(
        _intraday_trend_market(8), episode_length=4, slippage_model="none"
    )

    rollout = rollout_policy(ScriptedPolicy(actions), env)
    metrics = evaluate_policy(ScriptedPolicy(actions), env)

    # Enter BTC (fee on 1.0 turnover) and ride +1% a day, switch to flat ETH
    # (turnover 2.0), then go to cash (turnover 1.0).
    np.testing.assert_allclose(
        rollout.daily_returns,
        [0.999 * 1.01 - 1, 0.01, -0.002, -0.001],
        atol=1e-12,
    )
    np.testing.assert_allclose(rollout.turnover, [1, 0, 2, 1], atol=1e-12)
    np.testing.assert_allclose(rollout.costs, [0.001, 0, 0.002, 0.001])
    assert metrics == calculate_metrics(
        rollout.daily_returns,
        rollout.turnover,
        rollout.costs,
        rollout.weights,
    )
    assert metrics.turnover == pytest.approx(4.0)
    assert metrics.total_costs == pytest.approx(0.004)
    assert metrics.time_in_market == pytest.approx(0.75)


@pytest.mark.parametrize("wrap", [np.array, lambda a: np.array([a]), np.int64])
def test_predicted_actions_may_be_scalars_arrays_or_integers(wrap):
    policy = ScriptedPolicy([ETH, ETH, CASH], wrap=wrap)
    env = _env(_flat_market(6), episode_length=3)

    rollout = rollout_policy(policy, env)

    np.testing.assert_array_equal(rollout.weights, [[0, 1], [0, 1], [0, 0]])


def test_same_seed_reproduces_a_random_start_episode():
    market = random_market(40, seed=3)
    actions = [BTC] * 10

    def run(seed):
        env = _env(market, episode_length=10, random_start=True)
        return rollout_policy(ScriptedPolicy(actions), env, seed=seed)

    first, repeat, other = run(0), run(0), run(1)

    np.testing.assert_array_equal(first.daily_returns, repeat.daily_returns)
    assert not np.array_equal(first.daily_returns, other.daily_returns)


class _StubEnv:
    """The smallest environment the rollout accepts: one step, then stop."""

    def __init__(self, info):
        self.info = info
        self.actions: list[np.int64] = []

    def reset(self, *, seed=None):
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        self.actions.append(action)
        observation = np.zeros(3, dtype=np.float32)
        return observation, 0.0, False, True, dict(self.info)


_VALID_INFO = {
    "portfolio_return": 0.01,
    "turnover": 1.0,
    "fee": 0.001,
    "slippage": 0.0005,
    "weights": [1.0, 0.0],
}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("portfolio_return", "0.01"),
        ("turnover", None),
        ("fee", True),
        ("slippage", np.array([0.0005])),
    ],
)
def test_non_numeric_environment_info_is_rejected(key, value):
    env = _StubEnv({**_VALID_INFO, key: value})

    with pytest.raises(TypeError, match=f"{key} must be numeric"):
        rollout_policy(ScriptedPolicy([BTC]), env)


def test_numpy_and_integer_info_values_are_accepted():
    info = {
        **_VALID_INFO,
        "portfolio_return": np.float64(0.01),
        "turnover": 1,
        "fee": np.float64(0.001),
    }
    env = _StubEnv(info)

    rollout = rollout_policy(ScriptedPolicy([BTC]), env)

    np.testing.assert_allclose(rollout.daily_returns, [0.01])
    np.testing.assert_allclose(rollout.turnover, [1.0])
    np.testing.assert_allclose(rollout.costs, [0.0015])
    np.testing.assert_array_equal(rollout.weights, [[1.0, 0.0]])
    assert env.actions == [BTC]
    assert isinstance(env.actions[0], np.int64)
