"""Policy rollouts and evaluation on small, hand-checkable episodes."""

from __future__ import annotations

import numpy as np
import pytest

from advisor.config import EnvSettings
from advisor.env import CryptoAllocEnv
from advisor.eval import (
    action_shares,
    calculate_metrics,
    evaluate_policy,
    rollout_metrics,
    rollout_policy,
)
from advisor.eval.rollout import shares_from_counts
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
    """Stands in for a trained model's predict, replaying fixed actions.

    It plays one scripted action per step, wrapped by wrap to mimic the
    shapes a model may return, and records every observation and
    deterministic flag it was given so tests can inspect them.
    """

    num_timesteps = 0

    def __init__(self, actions, wrap=np.array):
        """Store the action script and the wrapper applied to each action."""
        self.actions = list(actions)
        self.wrap = wrap
        self.observations: list[np.ndarray] = []
        self.deterministic: list[bool] = []

    def predict(self, observation, *, deterministic=False):
        """Record the observation and flag, then return the next action.

        The step is the number of observations seen so far. A copy is stored
        so later in-place changes to the environment's buffer cannot alter
        what the policy is recorded as having seen.
        """
        step = len(self.observations)
        self.observations.append(observation.copy())
        self.deterministic.append(deterministic)
        return self.wrap(self.actions[step]), None


def _env(market, episode_length, *, random_start=False, **settings):
    """Build a real environment over market with all-zero features.

    The episode has episode_length steps and settings override the
    other EnvSettings, so tests choose the costs and nothing else.
    """
    features = zero_features(daily_index(len(market) // 2))
    return CryptoAllocEnv(
        features,
        market,
        settings=EnvSettings(episode_length=episode_length, **settings),
        random_start=random_start,
    )


def _flat_market(days):
    """Build a flat market (both coins at 100) so only costs move equity."""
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
    """A rollout records one row per step, with each observation pre-action.

    The recorded observations match what the policy was shown and the
    deterministic flag is always set, so an evaluation is a repeatable
    single episode and its inputs line up with the actions taken.
    """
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
    # 15 columns in all: 12 features plus 3 holdings.
    np.testing.assert_array_equal(rollout.observations[:, :12], 0)
    np.testing.assert_array_equal(
        rollout.observations[:, 12:],
        [[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0.5, 0.5], [1, 0, 0]],
    )
    np.testing.assert_array_equal(
        rollout.observations, np.asarray(policy.observations)
    )
    np.testing.assert_array_equal(rollout.actions, actions)
    assert rollout.actions.dtype == np.int64
    assert policy.deterministic == [True] * 5


def test_action_shares_count_each_action_and_handle_no_steps():
    """Shares are per-action fractions of the steps; no steps gives zeros.

    Index 3 (half and half) is never used, so it is listed with share 0.
    """
    assert action_shares(np.array([1, 1, 0, 2]), 4) == [0.25, 0.5, 0.25, 0.0]
    assert action_shares(np.array([], dtype=np.int64), 4) == [0.0] * 4
    assert shares_from_counts(np.array([1, 3])) == [0.25, 0.75]


def test_rollout_metrics_equal_calculate_metrics_on_the_rollout():
    """rollout_metrics scores a rollout exactly as calculate_metrics does."""
    rollout = rollout_policy(
        ScriptedPolicy([BTC, BTC, CASH]),
        _env(_intraday_trend_market(8), episode_length=3),
    )

    assert rollout_metrics(rollout) == calculate_metrics(
        rollout.daily_returns,
        rollout.turnover,
        rollout.costs,
        rollout.weights,
    )


def test_costs_combine_fee_and_slippage_for_each_trade():
    """Each trade costs turnover times (fee + slippage); holding is free.

    Worked by hand on a flat market, so the cost is the whole return and a
    missing or double-counted cost component would show immediately.
    """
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
    """Returns, turnover and costs of a four-day episode are worked by hand.

    evaluate_policy must also equal calculate_metrics on the same
    rollout, so the headline figures come from the recorded episode alone.
    """
    actions = [BTC, BTC, ETH, CASH]
    env = _env(
        _intraday_trend_market(8), episode_length=4, slippage_model="none"
    )

    rollout = rollout_policy(ScriptedPolicy(actions), env)
    metrics = evaluate_policy(ScriptedPolicy(actions), env)

    # Enter BTC (fee on 1.0 turnover) and ride +1% a day, switch to flat ETH
    # (turnover 2.0), then go to cash (turnover 1.0).
    # Each fee is 0.001 (the default fee rate) times turnover; slippage is
    # off, so the returns are -0.002 and -0.001 on the flat days.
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
    """The rollout accepts an action as a 0-d array, 1-element array or int.

    The parameter axis is the wrapper applied to each action; models differ
    in the shape they return, and all must drive the same episode.
    """
    policy = ScriptedPolicy([ETH, ETH, CASH], wrap=wrap)
    env = _env(_flat_market(6), episode_length=3)

    rollout = rollout_policy(policy, env)

    np.testing.assert_array_equal(rollout.weights, [[0, 1], [0, 1], [0, 0]])


def test_same_seed_reproduces_a_random_start_episode():
    """The same seed gives the same random-start episode; another seed differs.

    The rollout seeds the reset, so evaluations are reproducible while the
    inequality shows the seed is genuinely controlling the start.
    """
    market = random_market(40, seed=3)
    actions = [BTC] * 10

    def run(seed):
        """Roll out the scripted policy on a fresh random-start environment."""
        env = _env(market, episode_length=10, random_start=True)
        return rollout_policy(ScriptedPolicy(actions), env, seed=seed)

    first, repeat, other = run(0), run(0), run(1)

    np.testing.assert_array_equal(first.daily_returns, repeat.daily_returns)
    assert not np.array_equal(first.daily_returns, other.daily_returns)


class _StubEnv:
    """Stands in for CryptoAllocEnv, returning scripted info values.

    It simulates a one-step episode: reset gives a zero observation and
    step ends the episode (truncated) with the info it was given and
    records the action received.
    """

    def __init__(self, info):
        """Keep the info mapping each step returns and start no actions."""
        self.info = info
        self.actions: list[np.int64] = []

    def reset(self, *, seed=None):
        """Return a zero observation and empty info, ignoring seed."""
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        """Record the action and end the episode with the scripted info."""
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
        # True is an int subclass, so it needs explicit rejection.
        ("fee", True),
        ("slippage", np.array([0.0005])),
    ],
)
def test_non_numeric_environment_info_is_rejected(key, value):
    """A non-numeric info value raises a TypeError naming its key.

    The axes are the field and an offending value (string, None, bool or
    array). Bad values must stop the rollout rather than corrupt its returns.
    """
    env = _StubEnv({**_VALID_INFO, key: value})

    with pytest.raises(TypeError, match=f"{key} must be numeric"):
        rollout_policy(ScriptedPolicy([BTC]), env)


def test_numpy_and_integer_info_values_are_accepted():
    """NumPy floats and plain integers are valid numeric info values.

    Costs are the fee plus slippage (0.001 + 0.0005), and the action reaches
    the environment as np.int64 whatever the policy returned.
    """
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
