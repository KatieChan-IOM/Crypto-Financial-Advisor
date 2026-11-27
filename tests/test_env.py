"""Gymnasium allocation environment timing, costs, rewards and episodes.

CryptoAllocEnv is what SB3 trains on, so these tests pin its contract: a
decision at close t is filled at open t+1 (no look-ahead), costs come from
the shared execution engine, the differential Sharpe reward is bounded and
silent while it is unreliable, episodes have a fixed length and end by
truncation, and bad inputs are refused. Most tests use _environment, a
tiny market with hand-computable numbers, and step it with _run. Tests
that need realistic noise use random_market from tests.helpers. The
builders near the end (_features, _with_value, _reindexed and
_build) feed possibly invalid inputs to the constructor.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from advisor.config import EnvSettings, RewardType, load_config
from advisor.costs import corwin_schultz_spread
from advisor.env import CryptoAllocEnv
from advisor.env.crypto_alloc import episode_span, uniform_coverage_bounds
from advisor.features import FoldScaler, compute_features
from advisor.features.engineering import WARMUP_DAYS
from tests.helpers import (
    SYMBOLS,
    daily_index,
    market_frame,
    ohlc,
    random_market,
    zero_features,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "proto.yaml"


def _environment(
    days: int = 8,
    *,
    btc: dict[str, np.ndarray] | None = None,
    eth: dict[str, np.ndarray] | None = None,
    episode_length: int | None = None,
    random_start: bool = False,
    **settings: object,
) -> CryptoAllocEnv:
    """Small deterministic market: BTC +10% a day, ETH flat, no gaps.

    Features are all zeros, so only prices matter. Defaults are a 0.1% fee,
    no slippage and dsr_eta of 0.02. episode_length defaults to every
    step the days rows allow (days - 1); btc and eth replace
    a coin's bars and settings go to EnvSettings.
    """
    timestamps = daily_index(days)
    close = 100.0 * 1.1 ** np.arange(days)
    # Each open is the previous close, so there is no overnight gap and the
    # whole +10% happens after the fill.
    btc = btc or ohlc(np.concatenate(([100.0], close[:-1])), close)
    eth = eth or ohlc(np.full(days, 50.0), np.full(days, 50.0))
    settings = {
        "fee_rate": 0.001,
        "slippage_model": "none",
        "dsr_eta": 0.02,
        **settings,
        "episode_length": days - 1
        if episode_length is None
        else episode_length,
    }
    return CryptoAllocEnv(
        zero_features(timestamps),
        market_frame(timestamps, btc, eth),
        settings=EnvSettings(**settings),
        random_start=random_start,
    )


def _run(env: CryptoAllocEnv, actions) -> list[tuple]:
    """Step env once per action; return (observation, reward, info) each.

    The terminated and truncated flags are dropped, so a test that
    needs them steps the environment itself.
    """
    results = []
    for action in actions:
        observation, reward, _, _, info = env.step(int(action))
        results.append((observation, reward, info))
    return results


# The observation space is unbounded on purpose: FoldScaler does not clip
# the scaled features, and the derived cash weight can sit a rounding error
# below zero. Disregarding these two advisory warnings specifically.
@pytest.mark.filterwarnings(
    "ignore:.*Box observation space minimum value is -infinity:UserWarning"
)
@pytest.mark.filterwarnings(
    "ignore:.*Box observation space maximum value is infinity:UserWarning"
)
def test_env_checker_passes() -> None:
    """The environment satisfies Gymnasium's API contract (check_env).

    SB3 relies on that contract: space membership, dtypes and the reset and
    step signatures. The render check is skipped because the environment
    declares no render modes, so there is nothing for it to test.
    """
    check_env(_environment(), skip_render_check=True)


def test_observation_shape_dtype_and_action_space() -> None:
    """An observation is 15 float32 values and there are four actions.

    The 15 are the 12 scaled features, then the cash, BTC and ETH weights.
    Every episode starts fully in cash.
    """
    env = _environment()
    observation, _ = env.reset()

    assert observation.shape == (15,)
    assert observation.dtype == np.float32
    assert observation[-3:].tolist() == [1.0, 0.0, 0.0]
    assert env.action_space.n == 4


def test_decision_at_close_fills_at_next_open() -> None:
    """A decision at close t is filled at the next open, never at close t.

    Filling at close t (100) would earn the day's +10%; the fill at the open
    (120) buys above the close of 110 and loses 8.3% before the fee.
    """
    close = 100.0 * 1.1 ** np.arange(8)
    # The next open (120) differs from today's close (100), so the price the
    # trade was filled at can be told apart.
    opens = [100, 120, 130, 140, 150, 160, 170, 180]
    env = _environment(btc=ohlc(opens, close))
    env.reset()

    _, _, _, _, info = env.step(1)

    assert info["fill_prices"]["BTC/USDT"] == 120.0
    assert info["portfolio_return"] == pytest.approx((110 / 120) * 0.999 - 1)
    assert info["fee"] == pytest.approx(0.001)
    assert info["equity"] == pytest.approx((110 / 120) * 0.999)


def test_costs_are_subtracted_before_the_reward() -> None:
    """The reward is built from the net return, after costs.

    With no volatility penalty the reward equals the after-fee return, which
    is below the gross +10% of the day.
    """
    env = _environment(reward="volatility_penalized_return", vol_penalty=0.0)
    env.reset()

    _, reward, _, _, info = env.step(1)

    assert reward == pytest.approx(info["portfolio_return"])
    assert info["portfolio_return"] < 100.0 * 1.1 / 100.0 - 1.0


def test_slippage_is_charged_on_each_traded_weight_at_the_fill() -> None:
    """Slippage is the traded weight times each asset's rate, paid at the fill.

    A fixed 10 bps rate makes the amounts easy to check: entering BTC trades
    a weight of 1 and switching to ETH trades 2, so fee and slippage double.
    """
    env = _environment(slippage_model="fixed_bps", slippage_bps=10.0)
    env.reset()

    _, _, _, _, entry = env.step(1)
    _, _, _, _, switch = env.step(2)

    # Cash to BTC trades weight 1; BTC to ETH sells 1 and buys 1.
    assert entry["fee"] == pytest.approx(0.001)
    assert entry["slippage"] == pytest.approx(0.001)
    assert entry["portfolio_return"] == pytest.approx(0.998 * 1.1 - 1)
    assert switch["turnover"] == pytest.approx(2.0)
    assert switch["fee"] == pytest.approx(0.002)
    assert switch["slippage"] == pytest.approx(0.002)


def test_two_asset_drift_and_rebalance_match_a_hand_worked_example() -> None:
    """A 50/50 position drifts and is rebalanced exactly as worked by hand.

    It pins the drift before the fill, the fee on the drifted weights and the
    drift after the fill, for two assets moving differently at once.
    """
    # BTC: close 100, then +10% overnight and +10% in the day, then flat.
    # ETH: close 50, flat overnight and -20% in the day, then +10% overnight.
    btc = ohlc([100, 110, 121, 121], [100, 121, 121, 121])
    eth = ohlc([50, 50, 44, 44], [50, 40, 44, 44])
    env = _environment(days=4, btc=btc, eth=eth, episode_length=2)
    env.reset()

    _, _, _, _, first = env.step(3)
    _, _, _, _, second = env.step(3)

    # Entering 50/50 from cash: turnover 1; the day returns 0.5*10%-0.5*20%.
    assert first["turnover"] == pytest.approx(1.0)
    assert first["equity"] == pytest.approx(0.999 * 0.95)
    assert first["weights"] == pytest.approx([0.55 / 0.95, 0.4 / 0.95])
    # Overnight BTC is flat and ETH gains 10%, so the portfolio gains
    # (8/19) * 10% = 99/95 - 1 and the weights drift to 5/9 and 4/9. Moving
    # back to 50/50 trades 1/9, costing a fee of 1/9 * 0.1%.
    assert second["turnover"] == pytest.approx(1 / 9)
    assert second["fee"] == pytest.approx(1 / 9000)
    assert second["equity"] == pytest.approx(
        0.999 * 0.95 * (99 / 95) * (1 - 1 / 9000)
    )
    assert second["weights"] == pytest.approx([0.5, 0.5])


def test_constant_btc_matches_buy_and_hold_after_one_entry_fee() -> None:
    """Holding BTC for a whole episode equals buy-and-hold less one fee.

    A constant policy only trades at the first step, so any later cost or
    drift error would show in the final equity.
    """
    env = _environment(days=8)
    env.reset()
    truncated = False
    while not truncated:
        _, _, _, truncated, info = env.step(1)

    # Bought at the first open (100) and valued at the last close, which is
    # 1.1**7 higher after seven daily gains.
    price_ratio = (100.0 * 1.1**7) / 100.0
    assert info["equity"] == pytest.approx(price_ratio * (1 - 0.001))


def test_holdings_remain_long_only_and_within_budget() -> None:
    """Weights stay non-negative and sum to at most 1 whatever is chosen.

    The sequence uses all four actions and several switches between them, so
    drift and rebalancing never create a short or leveraged position.
    """
    env = _environment()
    env.reset()
    for action in (3, 2, 1, 0, 3, 1, 2):
        _, _, _, _, info = env.step(action)
        weights = np.asarray(info["weights"])
        assert (weights >= 0).all()
        assert weights.sum() <= 1.0 + 1e-12
        assert info["equity"] > 0


def test_same_seed_and_config_repeat_the_same_returns() -> None:
    """The same seed and config repeat the same start, actions and returns.

    Both the environment's random start and the sampled actions are seeded,
    so a seeded run is exactly reproducible.
    """

    def run() -> list[float]:
        """Run one seeded episode of random actions; return its net returns."""
        env = _environment(days=30, episode_length=10, random_start=True)
        env.reset(seed=19)
        env.action_space.seed(19)
        return [
            info["portfolio_return"]
            for _, _, info in _run(
                env, [env.action_space.sample() for _ in range(10)]
            )
        ]

    assert run() == run()


def test_observations_and_rewards_at_t_ignore_every_later_bar() -> None:
    """Nothing observed or earned up to day t depends on bars after day t.

    A copy of the market is replaced after day 90; observations, rewards,
    equity and slippage must agree until then. This is the direct guard
    against look-ahead in the features, the fills and the slippage rates.
    """
    # 60 warm-up days, then 30 compared steps up to day 90 and a 29-day
    # edited tail, so there is something after the edit to differ.
    days, last_day = 120, 90
    original = random_market(days, seed=1)
    changed = original.copy()
    later = changed["timestamp"] > original["timestamp"].iloc[last_day]
    # Replace everything after the last compared day with a different market.
    changed.loc[later] = random_market(days, seed=2).loc[later].to_numpy()

    def environment(market: pd.DataFrame) -> CryptoAllocEnv:
        """Build an environment on market scaled by its first 20 rows.

        Those rows lie before the edit, so both markets get identical scaling
        and any difference seen later can only come from the later bars.
        """
        features = compute_features(market)
        scaler = FoldScaler().fit(features.iloc[:20])
        scaled = pd.DataFrame(
            scaler.transform(features),
            index=features.index,
            columns=features.columns,
        )
        return CryptoAllocEnv(
            scaled,
            market,
            settings=EnvSettings(
                slippage_model="corwin_schultz",
                slippage_window=5,
                episode_length=len(scaled) - 1,
            ),
            random_start=False,
        )

    actions = np.random.default_rng(0).integers(0, 4, len(original))
    env_original, env_changed = environment(original), environment(changed)
    before = env_original.reset()[0], env_changed.reset()[0]
    np.testing.assert_array_equal(*before)

    # Features start after the warm-up, and step k fills on day WARMUP+k+1.
    compared = last_day - WARMUP_DAYS
    seen = _run(env_original, actions[:compared])
    seen_changed = _run(env_changed, actions[:compared])
    for (obs, reward, info), (obs_c, reward_c, info_c) in zip(
        seen, seen_changed, strict=True
    ):
        np.testing.assert_array_equal(obs, obs_c)
        assert reward == reward_c
        assert info["equity"] == info_c["equity"]
        assert info["slippage"] == info_c["slippage"]

    # The edit does change what happens afterwards, so the check has teeth.
    rest = actions[compared : days - WARMUP_DAYS - 1]
    assert (
        _run(env_original, rest)[-1][2]["equity"]
        != _run(env_changed, rest)[-1][2]["equity"]
    )


def test_fill_slippage_uses_only_bars_up_to_the_decision_day() -> None:
    """The slippage paid at a fill uses bars up to the decision day only.

    Inflating the fill day's high-low range must not change the cost, since
    that range is unknown when the decision is made at the previous close.
    """
    days, decision, window = 40, 20, 5
    market = random_market(days, seed=3)
    dates = daily_index(days)
    # Blow out the fill day's high-low range; it must not change the cost.
    changed = market.copy()
    fill_day = changed["timestamp"] == dates[decision + 1]
    changed.loc[fill_day, "high"] *= 1.5
    changed.loc[fill_day, "low"] *= 0.7

    btc = market[market["symbol"] == SYMBOLS[0]].sort_values("timestamp")
    known = btc.iloc[: decision + 1]
    expected = 0.5 * corwin_schultz_spread(known["high"], known["low"], window)
    # A zero rate would make the comparison vacuous: nothing could change.
    assert expected.iloc[-1] > 0

    for frame in (market, changed):
        env = CryptoAllocEnv(
            zero_features(dates[decision:]),
            frame,
            settings=EnvSettings(
                slippage_model="corwin_schultz",
                slippage_window=window,
                episode_length=1,
            ),
            random_start=False,
        )
        env.reset()
        _, _, _, _, info = env.step(1)
        assert info["slippage"] == pytest.approx(expected.iloc[-1])


def test_a_delayed_fill_executes_the_order_one_step_later() -> None:
    """With fill_delay 1 a decision at close t fills at the open of t+2.

    Holding BTC every day on a market that gains 10% a day: the first step
    only holds cash (the order is still waiting), and every later return is
    the undelayed one shifted by a day. The entry fee is paid at the delayed
    fill, and the fill price is the open two days after the decision.
    """
    opens = [100, 120, 130, 140, 150, 160, 170, 180]
    close = 100.0 * 1.1 ** np.arange(8)
    immediate = _environment(btc=ohlc(opens, close))
    delayed = _environment(btc=ohlc(opens, close), fill_delay=1)
    immediate.reset()
    delayed.reset()

    now = [info for _, _, info in _run(immediate, [1] * 7)]
    later = [info for _, _, info in _run(delayed, [1] * 7)]

    # Nothing has reached its fill on the first step: no trade, no return.
    assert later[0]["turnover"] == 0.0
    assert later[0]["portfolio_return"] == 0.0
    assert later[0]["weights"].tolist() == [0.0, 0.0]
    # The first order (decided at close 0) fills at the open of day 2.
    assert later[1]["fill_prices"]["BTC/USDT"] == 130.0
    assert later[1]["turnover"] == pytest.approx(1.0)
    assert later[1]["portfolio_return"] == pytest.approx(
        (121 / 130) * 0.999 - 1
    )
    # Afterwards the orders (all "hold BTC") change nothing, as without delay.
    assert [info["turnover"] for info in later[2:]] == pytest.approx(
        [0.0] * 5, abs=1e-12
    )
    # Holding BTC earns the same return per day with or without a delay.
    assert [info["portfolio_return"] for info in later[2:]] == pytest.approx(
        [info["portfolio_return"] for info in now[2:]]
    )


def test_a_delayed_observation_shows_held_weights_not_waiting_orders() -> None:
    """The observation lists the weights held, not the order in the queue.

    After the first step the order for BTC is waiting, so the observation
    still shows all cash; after the second it shows the BTC position. A
    reset clears the queue, so a new episode again starts by holding cash.
    """
    env = _environment(fill_delay=1)
    env.reset()

    first, _, _, _, _ = env.step(1)
    second, _, _, _, _ = env.step(1)

    assert first[-3:].tolist() == [1.0, 0.0, 0.0]
    assert second[-3:][1] > 0.99
    env.reset()
    _, _, _, _, after_reset = env.step(1)
    assert after_reset["turnover"] == 0.0
    assert after_reset["weights"].tolist() == [0.0, 0.0]


def test_a_delayed_fill_pays_the_slippage_known_at_the_decision_day() -> None:
    """A delayed order pays the spread of its decision day, not the fill day.

    Slippage uses only data up to the day the order was chosen. Blowing out
    the high-low range of the two days after the decision (the day before
    the fill and the fill day) must not change the cost of a fill_delay-1
    order, which would otherwise be using look-ahead information.
    """
    days, decision, window = 40, 20, 5
    market = random_market(days, seed=3)
    dates = daily_index(days)
    changed = market.copy()
    after = changed["timestamp"].isin(
        [dates[decision + 1], dates[decision + 2]]
    )
    changed.loc[after, "high"] *= 1.5
    changed.loc[after, "low"] *= 0.7

    btc = market[market["symbol"] == SYMBOLS[0]].sort_values("timestamp")
    known = btc.iloc[: decision + 1]
    expected = 0.5 * corwin_schultz_spread(known["high"], known["low"], window)
    assert expected.iloc[-1] > 0

    for frame in (market, changed):
        env = CryptoAllocEnv(
            zero_features(dates[decision:]),
            frame,
            settings=EnvSettings(
                slippage_model="corwin_schultz",
                slippage_window=window,
                fill_delay=1,
                episode_length=2,
            ),
            random_start=False,
        )
        env.reset()
        env.step(1)
        _, _, _, _, info = env.step(1)
        assert info["slippage"] == pytest.approx(expected.iloc[-1])


@pytest.mark.parametrize("action", [0, 1, 2, 3])
def test_differential_sharpe_stays_bounded_on_noisy_markets(
    action: int,
) -> None:
    """Differential Sharpe rewards stay finite and small on noisy markets.

    A review on 15/11 found rewards up to 1e8 when the variance estimate was
    tiny; the burn-in and the variance floor must prevent that. The parameter
    is the constant action held (0 cash, 1 BTC, 2 ETH, 3 half and half).
    """
    rewards = []
    # Many seeds, because the blow-ups came from rare few-return variance
    # estimates early in an episode rather than from typical ones.
    for seed in range(40):
        market = random_market(260, seed=seed)
        dates = daily_index(260)
        env = CryptoAllocEnv(
            zero_features(dates[60:]),
            market,
            settings=EnvSettings(
                slippage_model="corwin_schultz",
                dsr_eta=0.01,
                episode_length=120,
            ),
        )
        env.reset(seed=seed)
        rewards += [r for _, r, _ in _run(env, [action] * 120)]

    assert np.isfinite(rewards).all()
    # Far above any sensible per-step reward, yet far below the 1e8 once seen.
    assert max(abs(r) for r in rewards) < 100
    if action == 0:
        # Cash returns are exactly zero, so there is no variance to divide by.
        assert set(rewards) == {0.0}


def test_differential_sharpe_is_silent_during_burn_in() -> None:
    """The differential Sharpe reward is zero for the first burn-in steps.

    dsr_burn_in returns are needed before the estimate is usable: with a
    handful it divides by a tiny variance and is noise. It must still switch
    on afterwards, so burn-in cannot silence the reward for good.
    """
    env = _environment(days=60, episode_length=50)
    env.reset()

    rewards = [r for _, r, _ in _run(env, [1] * 50)]

    burn_in = EnvSettings().dsr_burn_in
    assert burn_in == 20
    assert rewards[:burn_in] == [0.0] * burn_in
    assert any(reward != 0.0 for reward in rewards[burn_in:])


def test_burn_in_and_variance_floor_come_from_the_settings() -> None:
    """A shorter burn-in switches the reward on sooner; a high floor never.

    The burn-in and variance floor are settings (so the config hash covers
    them), not module constants. With a burn-in of 5 the reward is silent for
    exactly 5 steps and live after; with a variance floor above any variance
    the differential Sharpe reward stays at zero however long the run.
    """

    def rewards(**settings: object) -> list[float]:
        """Hold BTC for 50 steps on a market with varying returns."""
        env = _environment(days=60, episode_length=50, **settings)
        env.reset()
        return [r for _, r, _ in _run(env, [1] * 50)]

    short = rewards(dsr_burn_in=5)
    never = rewards(dsr_variance_floor=1.0)

    assert short[:5] == [0.0] * 5
    assert any(reward != 0.0 for reward in short[5:20])
    assert never == [0.0] * 50


def test_volatility_penalty_has_its_own_weight() -> None:
    """vol_penalty scales the volatility term and nothing else.

    At zero the reward is the net return. At 1.0 it is never higher and is
    lower once the running volatility is positive.
    """

    def run(penalty: float) -> tuple[list[float], list[float]]:
        """Run 29 steps of constant BTC; return (rewards, net returns)."""
        env = _environment(
            days=30,
            reward="volatility_penalized_return",
            vol_penalty=penalty,
        )
        env.reset()
        results = _run(env, [1] * 29)
        return (
            [reward for _, reward, _ in results],
            [info["portfolio_return"] for _, _, info in results],
        )

    rewards, returns = run(0.0)
    assert rewards == pytest.approx(returns)
    penalised, returns = run(1.0)
    # The penalty is never negative, so only rounding could break this.
    assert all(p <= r + 1e-15 for p, r in zip(penalised, returns, strict=True))
    # The entry fee makes the first returns differ, giving a volatility of
    # about 5e-4, far above this margin.
    assert any(p < r - 1e-6 for p, r in zip(penalised, returns, strict=True))


@pytest.mark.parametrize(
    "reward_type",
    ["differential_sharpe", "volatility_penalized_return", "net_log_return"],
)
def test_reward_variants_remain_finite(reward_type: RewardType) -> None:
    """Every reward type stays finite when the allocation changes each step.

    The parameter is the reward type. Cycling through the four actions
    exercises trading costs and varying returns.
    """
    env = _environment(reward=reward_type)
    env.reset()

    rewards = [r for _, r, _ in _run(env, [i % 4 for i in range(7)])]

    assert np.isfinite(rewards).all()


def test_net_log_return_is_the_log_of_one_plus_the_net_return() -> None:
    """The plain-growth reward is log(1 + net return), costs included.

    It needs no burn-in and ignores the running moments and vol_penalty.
    Entering BTC pays the fee on the first step, so the first reward is
    below the gross log growth, and the rewards sum to the log of equity.
    """
    env = _environment(days=30, reward="net_log_return", vol_penalty=5.0)
    env.reset()

    results = _run(env, [1] * 29)

    rewards = [reward for _, reward, _ in results]
    returns = [info["portfolio_return"] for _, _, info in results]
    assert rewards == pytest.approx(np.log1p(returns))
    assert rewards[0] < np.log(1.1)
    assert sum(rewards) == pytest.approx(np.log(results[-1][2]["equity"]))
    # No burn-in: the very first step already earns a reward.
    assert rewards[0] != 0.0


def test_every_episode_has_the_configured_length_and_is_truncated() -> None:
    """Every episode has exactly episode_length steps and is truncated.

    There is no terminal state, so terminated stays false and learners
    can keep bootstrapping from the last value. Stepping on afterwards raises.
    """
    days, length = 30, 10
    env = _environment(days=days, episode_length=length, random_start=True)
    dates = daily_index(days)
    starts = set()
    # Enough seeds to draw all 20 possible starts; seeding keeps it fixed.
    for seed in range(200):
        _, info = env.reset(seed=seed)
        starts.add(info["date"])
        steps = 0
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, _ = env.step(0)
            steps += 1
        assert steps == length
        assert truncated and not terminated

    # Starts cover the whole range that leaves room for a full episode.
    assert starts == set(dates[: days - length])
    with pytest.raises(RuntimeError, match="episode has ended"):
        env.step(0)


@pytest.mark.parametrize(("shortest", "edge_coverage"), [(1, 10), (4, 7)])
def test_uniform_coverage_gives_every_step_the_same_chance(
    shortest: int, edge_coverage: int
) -> None:
    """Counting every allowed virtual start covers each step length times.

    With 40 steps and episodes of 10, a shortest episode of 1 covers every
    step exactly 10 times. A shortest episode of 4 lets the first and last 3
    steps be reached by slightly fewer starts, 10 - 4 + 1 = 7 at the very
    edge, and leaves the rest at 10. Episodes are never shorter than allowed
    and never leave the data.
    """
    n_steps, length = 40, 10
    low, high = uniform_coverage_bounds(n_steps, length, shortest)
    coverage = np.zeros(n_steps, dtype=int)

    for virtual_start in range(low, high + 1):
        first, count = episode_span(virtual_start, n_steps, length)
        assert shortest <= count <= length
        assert first >= 0 and first + count <= n_steps
        coverage[first : first + count] += 1

    assert coverage[0] == coverage[-1] == edge_coverage
    assert (coverage[shortest - 1 : n_steps - shortest + 1] == length).all()
    assert coverage.max() == length


def test_a_full_length_episode_is_the_special_case_of_equal_lengths() -> None:
    """With shortest equal to length the start range is the full-length one."""
    assert uniform_coverage_bounds(40, 10, 10) == (0, 30)
    assert episode_span(0, 40, 10) == (0, 10)
    assert episode_span(30, 40, 10) == (30, 10)
    # Past either end the episode is clipped to the data.
    assert episode_span(-3, 40, 10) == (0, 7)
    assert episode_span(35, 40, 10) == (35, 5)


def test_uniform_coverage_episodes_are_short_at_the_edges() -> None:
    """Edge episodes are shorter, truncate at their length and stay in data.

    With the default full-length sampling the first day starts one episode in
    twenty; with uniform coverage every step is equally likely to be visited
    (10 of the 38 virtual starts) and some episodes are shorter than the
    configured length, never below dsr_burn_in + 1 steps.
    """
    days, length, burn_in = 30, 10, 0
    steps_available = days - 1

    def visits(sampling: str) -> tuple[np.ndarray, list[int]]:
        """Return how often each step is visited and every episode length."""
        env = _environment(
            days=days,
            episode_length=length,
            random_start=True,
            episode_sampling=sampling,
            dsr_burn_in=burn_in,
        )
        dates = list(daily_index(days))
        visited = np.zeros(steps_available)
        lengths = []
        for seed in range(4000):
            _, info = env.reset(seed=seed)
            first = dates.index(info["date"])
            steps = 0
            truncated = False
            while not truncated:
                _, _, _, truncated, _ = env.step(0)
                steps += 1
            visited[first : first + steps] += 1
            lengths.append(steps)
            assert first + steps <= steps_available
        return visited / 4000, lengths

    uniform, uniform_lengths = visits("uniform_coverage")
    full, full_lengths = visits("full_length")

    assert set(full_lengths) == {length}
    assert min(uniform_lengths) >= burn_in + 1
    assert max(uniform_lengths) == length
    assert min(uniform_lengths) < length
    # Every step has a 10 in 38 chance under uniform coverage (a virtual
    # start in the 38 possible ones lands an episode on it).
    np.testing.assert_allclose(uniform, length / 38, atol=0.03)
    # With full-length episodes the first step is reached from one start of 20.
    assert full[0] == pytest.approx(1 / 20, abs=0.03)
    assert uniform[0] > 4 * full[0]


def test_the_shortest_episode_never_exceeds_the_episode_length() -> None:
    """A burn-in longer than the episode leaves no room for shorter episodes.

    With dsr_burn_in 20 and 10-step episodes the shortest allowed episode is
    the full 10, so uniform coverage behaves like full-length sampling.
    """
    env = _environment(
        days=30,
        episode_length=10,
        random_start=True,
        episode_sampling="uniform_coverage",
        dsr_burn_in=20,
    )
    lengths = set()
    for seed in range(100):
        env.reset(seed=seed)
        steps, truncated = 0, False
        while not truncated:
            _, _, _, truncated, _ = env.step(0)
            steps += 1
        lengths.add(steps)

    assert lengths == {10}


def test_episode_longer_than_the_data_is_rejected() -> None:
    """An episode_length the feature rows cannot hold is refused.

    Eight rows allow only seven fills, since the last row is observed and
    never acted on, so an eight-step episode would run off the data.
    """
    with pytest.raises(ValueError, match="episode_length"):
        _environment(days=8, episode_length=8)


def test_from_config_passes_every_environment_setting() -> None:
    """from_config builds the same environment as explicit settings.

    Every setting differs from its default, so one that from_config failed
    to forward would give different rewards or equity.
    """
    config = replace(
        load_config(CONFIG_PATH),
        reward="volatility_penalized_return",
        fee_rate=0.002,
        slippage_model="fixed_bps",
        slippage_bps=7.0,
        slippage_window=10,
        dsr_eta=0.05,
        vol_penalty=2.0,
        episode_length=25,
    )
    market = random_market(150, seed=5)
    dates = daily_index(150)
    features = zero_features(dates[60:])
    explicit = CryptoAllocEnv(
        features,
        market,
        settings=EnvSettings(
            fee_rate=0.002,
            slippage_model="fixed_bps",
            slippage_bps=7.0,
            slippage_window=10,
            reward="volatility_penalized_return",
            dsr_eta=0.05,
            vol_penalty=2.0,
            episode_length=25,
        ),
        random_start=False,
    )
    from_config = CryptoAllocEnv.from_config(
        config, features, market, random_start=False
    )
    explicit.reset()
    from_config.reset()

    # Five actions repeated to the 25-step episode, mixing every allocation.
    actions = [1, 2, 3, 0, 1] * 5
    for (_, reward, info), (_, reward_c, info_c) in zip(
        _run(explicit, actions), _run(from_config, actions), strict=True
    ):
        assert reward == reward_c
        assert info["equity"] == info_c["equity"]


def test_from_config_episode_length_override_applies_to_the_episode() -> None:
    """The episode_length override shortens the episode, not the config.

    Evaluation slices are shorter than a training episode. The config's own
    180 would not even fit in these 40 rows.
    """
    config = load_config(CONFIG_PATH)
    dates = daily_index(100)
    env = CryptoAllocEnv.from_config(
        replace(config, slippage_model="none"),
        zero_features(dates[60:]),
        random_market(100, seed=5),
        episode_length=3,
        random_start=False,
    )
    env.reset()

    truncated = [env.step(0)[3] for _ in range(3)]

    assert truncated == [False, False, True]
    assert config.episode_length == 180


def _features(days: int = 8) -> pd.DataFrame:
    """Return all-zero features for days consecutive UTC days (valid)."""
    return zero_features(daily_index(days))


def _with_value(value: float) -> pd.DataFrame:
    """Return valid features with value planted in one cell (row 2, col 3).

    A single bad cell inside an otherwise valid frame.
    """
    features = _features()
    features.iloc[2, 3] = value
    return features


def _reindexed(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Return valid 8-row features relabelled with the given index."""
    return _features().set_axis(index)


def _build(
    features: object,
    market: pd.DataFrame | None = None,
    *,
    episode_length: int = 3,
    random_start: object = False,
) -> CryptoAllocEnv:
    """Build a three-step, no-slippage environment from possibly bad inputs.

    Arguments are passed through unchecked (hence the type: ignore), so a
    test can hand the constructor invalid values. The market defaults to an
    8-day random one, which covers the default features.
    """
    return CryptoAllocEnv(
        features,  # type: ignore[arg-type]
        random_market(8) if market is None else market,
        settings=EnvSettings(
            slippage_model="none", episode_length=episode_length
        ),
        random_start=random_start,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("make_features", "error", "match"),
    [
        (lambda: np.zeros((8, 12)), TypeError, "must be a DataFrame"),
        (lambda: zero_features(daily_index(0)), ValueError, "two rows"),
        (lambda: _features().iloc[:, :-1], ValueError, "12 market columns"),
        (lambda: _features().iloc[:, ::-1], ValueError, "12 market columns"),
        (
            lambda: _features().reset_index(drop=True),
            ValueError,
            "must have a DatetimeIndex",
        ),
        (
            lambda: _features().tz_localize(None),
            ValueError,
            "must be UTC midnight",
        ),
        (
            lambda: _features().tz_convert("Asia/Tokyo"),
            ValueError,
            "must be UTC midnight",
        ),
        (
            lambda: _reindexed(daily_index(8) + pd.Timedelta("1h")),
            ValueError,
            "must be UTC midnight",
        ),
        (
            lambda: _reindexed(daily_index(8)[[0, 1, 1, 3, 4, 5, 6, 7]]),
            ValueError,
            "unique and ordered",
        ),
        (lambda: _features().iloc[::-1], ValueError, "unique and ordered"),
        (
            lambda: _features().drop(daily_index(8)[3]),
            ValueError,
            "consecutive daily bars",
        ),
        (lambda: _with_value(np.nan), ValueError, "features must be finite"),
        (lambda: _with_value(np.inf), ValueError, "features must be finite"),
    ],
)
def test_invalid_features_are_rejected(
    make_features, error: type[Exception], match: str
) -> None:
    """Malformed feature frames are refused with a specific message.

    make_features builds the frame under test fresh for each case: not a
    frame, empty, wrong or reordered columns, a non-datetime index, a non-UTC
    or off-midnight index, duplicate, unordered or missing days, and NaN or
    infinite values. Each would misalign features and prices or feed
    non-finite numbers to the policy.
    """
    with pytest.raises(error, match=match):
        _build(make_features())


def test_a_single_feature_row_is_rejected() -> None:
    """One feature row is refused, because a step needs a next row to fill on.

    n rows allow n - 1 steps, so a single row would allow none.
    """
    with pytest.raises(ValueError, match="at least two rows"):
        _build(_features(1), random_market(1), episode_length=1)


@pytest.mark.parametrize("random_start", [1, 0, "true", None])
def test_random_start_must_be_a_bool(random_start: object) -> None:
    """random_start must be a real bool.

    The parameters are truthy or falsy look-alikes (ints, a string, None)
    that would otherwise silently choose a start mode.
    """
    with pytest.raises(TypeError, match="random_start must be a bool"):
        _build(_features(), random_start=random_start)


@pytest.mark.parametrize(
    "market",
    [
        random_market(7),  # ends a day before the features do
        random_market(8, start="2017-10-17"),  # starts a day after them
    ],
    ids=["ends early", "starts late"],
)
def test_market_must_cover_every_feature_date(market: pd.DataFrame) -> None:
    """Prices must exist for every feature date.

    The parameters are markets that end a day before the features or start a
    day after them. A missing price would otherwise become a NaN return.
    """
    with pytest.raises(ValueError, match="does not cover every feature date"):
        _build(_features(), market)


def test_slippage_window_must_be_full_on_the_first_feature_date() -> None:
    """The first feature date needs a full slippage window behind it.

    Otherwise the first fills would be charged an undefined rate.
    """
    days, window = 30, 5
    market = random_market(days)

    def build(first_feature_day: int) -> CryptoAllocEnv:
        """Build an environment whose features start on the given day index."""
        return CryptoAllocEnv(
            zero_features(daily_index(days)[first_feature_day:]),
            market,
            settings=EnvSettings(
                slippage_model="corwin_schultz",
                slippage_window=window,
                episode_length=3,
            ),
            random_start=False,
        )

    # The first estimate needs bars 0 and 1, so the window first fills on
    # day window; one day earlier the rate is still undefined.
    build(window)
    with pytest.raises(ValueError, match="slippage rates are undefined"):
        build(window - 1)


def test_missing_warm_up_leaves_slippage_undefined() -> None:
    """A market too short to fill the slippage window is refused.

    Eight days cannot fill a 30-day window, so the corwin_schultz rate is
    undefined for every feature date and the environment must not guess one.
    """
    with pytest.raises(ValueError, match="undefined for BTC/USDT"):
        _environment(slippage_model="corwin_schultz", slippage_window=30)


def test_reset_rejects_options_but_accepts_an_empty_mapping() -> None:
    """reset supports no options: a non-empty mapping raises.

    Ignoring options silently would hide a caller's wrong assumption. The
    error lists the keys sorted, and an empty mapping is accepted.
    """
    env = _environment()

    with pytest.raises(ValueError, match=r"options: \['a', 'b'\]"):
        env.reset(options={"b": 1, "a": 2})
    assert env.reset(options={})[1]["date"] == daily_index(8)[0]


@pytest.mark.parametrize("action", [-1, 4, 1.5, "1", None])
def test_invalid_actions_are_rejected_and_the_episode_continues(
    action: object,
) -> None:
    """An invalid action raises ValueError and consumes no step.

    The parameters are out-of-range integers and non-integer look-alikes (a
    float, a string, None).
    """
    env = _environment()
    env.reset()

    with pytest.raises(ValueError, match="invalid action"):
        env.step(action)

    # The rejected action did not consume a step or move the clock.
    _, _, _, _, info = env.step(1)
    assert info["date"] == daily_index(8)[1]


def test_step_info_dates_and_episode_end_flags() -> None:
    """info dates and the end-of-episode flags follow the episode.

    terminated is never true and truncated turns on only at the last
    step. Reset reports the first date with an equity of 1.0.
    """
    days = 6
    dates = daily_index(days)
    env = _environment(days=days, episode_length=3)
    _, reset_info = env.reset()

    flags = []
    for step in range(1, 4):
        _, _, terminated, truncated, info = env.step(0)
        # The day just reached is both the new observation and the fill day.
        assert info["date"] == info["fill_date"] == dates[step]
        flags.append((terminated, truncated))

    assert reset_info == {"date": dates[0], "equity": 1.0}
    assert flags == [(False, False), (False, False), (False, True)]


def test_selling_to_cash_is_charged_and_leaves_an_all_cash_observation() -> (
    None
):
    """Selling everything pays the exit fee and shows 100% cash again.

    Cash earns nothing, so the exit step's return is the fee alone.
    """
    env = _environment(days=6)
    env.reset()

    bought, _, _, _, entry = env.step(1)
    sold, _, _, _, exit_ = env.step(0)

    assert bought[-3:].tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert entry["equity"] > 1.0
    assert exit_["turnover"] == pytest.approx(1.0)
    assert exit_["fee"] == pytest.approx(0.001)
    assert exit_["weights"].tolist() == [0.0, 0.0]
    assert sold[-3:].tolist() == [1.0, 0.0, 0.0]
    # Cash earns nothing, so the exit step only pays its fee.
    assert exit_["portfolio_return"] == pytest.approx(-0.001)


@pytest.mark.parametrize(
    "reward_type", ["differential_sharpe", "volatility_penalized_return"]
)
def test_rewards_match_the_formulas_on_plain_sample_moments(
    reward_type: RewardType,
) -> None:
    """Both rewards equal their closed-form formulas on sample moments.

    The parameter is the reward type. Expected values are recomputed with
    NumPy from the returns before each step, independently of the
    environment's running update, so the recursion, the sample-moment start
    and the burn-in are all checked.
    """
    days, penalty = 60, 0.5
    env = CryptoAllocEnv(
        _features(days),
        random_market(days, seed=4),
        settings=EnvSettings(
            slippage_model="none",
            reward=reward_type,
            # So small that 1/n dominates: moments are plain sample averages.
            dsr_eta=0.001,
            vol_penalty=penalty,
            episode_length=days - 1,
        ),
        random_start=False,
    )
    env.reset()
    results = _run(env, [1] * (days - 1))
    returns = np.array([info["portfolio_return"] for _, _, info in results])

    for count, (_, reward, _) in enumerate(results):
        # The reward uses the moments of the returns before this one.
        seen, latest = returns[:count], returns[count]
        if reward_type == "volatility_penalized_return":
            # std is sqrt(B - A**2) of the sample moments.
            expected = latest - penalty * (seen.std() if count else 0.0)
        elif count < EnvSettings().dsr_burn_in:
            expected = 0.0
        else:
            # [B(R - A) - A(R**2 - B)/2] / (B - A**2)**1.5. Noisy returns
            # keep the variance far above the floor, so no floor applies.
            mean, square = seen.mean(), (seen**2).mean()
            expected = (
                square * (latest - mean) - 0.5 * mean * (latest**2 - square)
            ) / (square - mean**2) ** 1.5
        assert reward == pytest.approx(expected, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("growth", [1.01, 1.07, 1.3])
def test_differential_sharpe_is_zero_when_returns_do_not_vary(
    growth: float,
) -> None:
    """Identical returns give a reward of exactly zero, not rounding noise.

    The parameter is the constant daily BTC growth factor (1%, 7% and 30%).
    With no fee every return is equal, so the variance is zero in theory.
    """
    days = 60
    close = 100.0 * growth ** np.arange(days)
    btc = ohlc(np.concatenate(([100.0], close[:-1])), close)
    env = _environment(days=days, btc=btc, episode_length=50, fee_rate=0.0)
    env.reset()

    results = _run(env, [1] * 50)

    # Identical returns leave only rounding noise in the variance, which the
    # variance floor must stop from being divided by.
    assert [reward for _, reward, _ in results] == [0.0] * 50
