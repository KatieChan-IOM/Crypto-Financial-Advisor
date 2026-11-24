"""Gymnasium allocation environment timing, costs, rewards and episodes."""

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
from advisor.env import crypto_alloc as crypto_alloc_module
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
    """Small deterministic market: BTC +10% a day, ETH flat, no gaps."""
    timestamps = daily_index(days)
    close = 100.0 * 1.1 ** np.arange(days)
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
    """Observation, reward and info for each action taken in turn."""
    results = []
    for action in actions:
        observation, reward, _, _, info = env.step(int(action))
        results.append((observation, reward, info))
    return results


def test_env_checker_passes() -> None:
    check_env(_environment())


def test_observation_shape_dtype_and_action_space() -> None:
    env = _environment()
    observation, _ = env.reset()

    assert observation.shape == (15,)
    assert observation.dtype == np.float32
    assert observation[-3:].tolist() == [1.0, 0.0, 0.0]
    assert env.action_space.n == 4


def test_decision_at_close_fills_at_next_open() -> None:
    close = 100.0 * 1.1 ** np.arange(8)
    opens = [100, 120, 130, 140, 150, 160, 170, 180]
    env = _environment(btc=ohlc(opens, close))
    env.reset()

    _, _, _, _, info = env.step(1)

    assert info["fill_prices"]["BTC/USDT"] == 120.0
    assert info["portfolio_return"] == pytest.approx((110 / 120) * 0.999 - 1)
    assert info["fee"] == pytest.approx(0.001)
    assert info["equity"] == pytest.approx((110 / 120) * 0.999)


def test_costs_are_subtracted_before_the_reward() -> None:
    env = _environment(reward="volatility_penalized_return", vol_penalty=0.0)
    env.reset()

    _, reward, _, _, info = env.step(1)

    assert reward == pytest.approx(info["portfolio_return"])
    assert info["portfolio_return"] < 100.0 * 1.1 / 100.0 - 1.0


def test_slippage_is_charged_on_each_traded_weight_at_the_fill() -> None:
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
    env = _environment(days=8)
    env.reset()
    truncated = False
    while not truncated:
        _, _, _, truncated, info = env.step(1)

    price_ratio = (100.0 * 1.1**7) / 100.0
    assert info["equity"] == pytest.approx(price_ratio * (1 - 0.001))


def test_holdings_remain_long_only_and_within_budget() -> None:
    env = _environment()
    env.reset()
    for action in (3, 2, 1, 0, 3, 1, 2):
        _, _, _, _, info = env.step(action)
        weights = np.asarray(info["weights"])
        assert (weights >= 0).all()
        assert weights.sum() <= 1.0 + 1e-12
        assert info["equity"] > 0


def test_same_seed_and_config_repeat_the_same_returns() -> None:
    def run() -> list[float]:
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
    days, last_day = 120, 90
    original = random_market(days, seed=1)
    changed = original.copy()
    later = changed["timestamp"] > original["timestamp"].iloc[last_day]
    # Replace everything after the last compared day with a different market.
    changed.loc[later] = random_market(days, seed=2).loc[later].to_numpy()

    def environment(market: pd.DataFrame) -> CryptoAllocEnv:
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


@pytest.mark.parametrize("action", [0, 1, 2, 3])
def test_differential_sharpe_stays_bounded_on_noisy_markets(
    action: int,
) -> None:
    rewards = []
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
    assert max(abs(r) for r in rewards) < 100
    if action == 0:
        assert set(rewards) == {0.0}


def test_differential_sharpe_is_silent_during_burn_in() -> None:
    env = _environment(days=60, episode_length=50)
    env.reset()

    rewards = [r for _, r, _ in _run(env, [1] * 50)]

    burn_in = crypto_alloc_module.DSR_BURN_IN
    assert rewards[:burn_in] == [0.0] * burn_in
    assert any(reward != 0.0 for reward in rewards[burn_in:])


def test_volatility_penalty_has_its_own_weight() -> None:
    def run(penalty: float) -> tuple[list[float], list[float]]:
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
    assert all(p <= r + 1e-15 for p, r in zip(penalised, returns, strict=True))
    assert any(p < r - 1e-6 for p, r in zip(penalised, returns, strict=True))


@pytest.mark.parametrize(
    "reward_type", ["differential_sharpe", "volatility_penalized_return"]
)
def test_reward_variants_remain_finite(reward_type: RewardType) -> None:
    env = _environment(reward=reward_type)
    env.reset()

    rewards = [r for _, r, _ in _run(env, [i % 4 for i in range(7)])]

    assert np.isfinite(rewards).all()


def test_every_episode_has_the_configured_length_and_is_truncated() -> None:
    days, length = 30, 10
    env = _environment(days=days, episode_length=length, random_start=True)
    dates = daily_index(days)
    starts = set()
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


def test_episode_longer_than_the_data_is_rejected() -> None:
    with pytest.raises(ValueError, match="episode_length"):
        _environment(days=8, episode_length=8)


def test_from_config_passes_every_environment_setting() -> None:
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

    actions = [1, 2, 3, 0, 1] * 5
    for (_, reward, info), (_, reward_c, info_c) in zip(
        _run(explicit, actions), _run(from_config, actions), strict=True
    ):
        assert reward == reward_c
        assert info["equity"] == info_c["equity"]


def test_from_config_episode_length_override_applies_to_the_episode() -> None:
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
    return zero_features(daily_index(days))


def _with_value(value: float) -> pd.DataFrame:
    features = _features()
    features.iloc[2, 3] = value
    return features


def _reindexed(index: pd.DatetimeIndex) -> pd.DataFrame:
    return _features().set_axis(index)


def _build(
    features: object,
    market: pd.DataFrame | None = None,
    *,
    episode_length: int = 3,
    random_start: object = False,
) -> CryptoAllocEnv:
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
    with pytest.raises(error, match=match):
        _build(make_features())


def test_a_single_feature_row_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least two rows"):
        _build(_features(1), random_market(1), episode_length=1)


@pytest.mark.parametrize("random_start", [1, 0, "true", None])
def test_random_start_must_be_a_bool(random_start: object) -> None:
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
    with pytest.raises(ValueError, match="does not cover every feature date"):
        _build(_features(), market)


def test_slippage_window_must_be_full_on_the_first_feature_date() -> None:
    days, window = 30, 5
    market = random_market(days)

    def build(first_feature_day: int) -> CryptoAllocEnv:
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
    # day ``window``; one day earlier the rate is still undefined.
    build(window)
    with pytest.raises(ValueError, match="slippage rates are undefined"):
        build(window - 1)


def test_missing_warm_up_leaves_slippage_undefined() -> None:
    with pytest.raises(ValueError, match="undefined for BTC/USDT"):
        _environment(slippage_model="corwin_schultz", slippage_window=30)


def test_reset_rejects_options_but_accepts_an_empty_mapping() -> None:
    env = _environment()

    with pytest.raises(ValueError, match=r"options: \['a', 'b'\]"):
        env.reset(options={"b": 1, "a": 2})
    assert env.reset(options={})[1]["date"] == daily_index(8)[0]


@pytest.mark.parametrize("action", [-1, 4, 1.5, "1", None])
def test_invalid_actions_are_rejected_and_the_episode_continues(
    action: object,
) -> None:
    env = _environment()
    env.reset()

    with pytest.raises(ValueError, match="invalid action"):
        env.step(action)

    # The rejected action did not consume a step or move the clock.
    _, _, _, _, info = env.step(1)
    assert info["date"] == daily_index(8)[1]


def test_step_info_dates_and_episode_end_flags() -> None:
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
        seen, latest = returns[:count], returns[count]
        if reward_type == "volatility_penalized_return":
            expected = latest - penalty * (seen.std() if count else 0.0)
        elif count < crypto_alloc_module.DSR_BURN_IN:
            expected = 0.0
        else:
            mean, square = seen.mean(), (seen**2).mean()
            expected = (
                square * (latest - mean) - 0.5 * mean * (latest**2 - square)
            ) / (square - mean**2) ** 1.5
        assert reward == pytest.approx(expected, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("growth", [1.01, 1.07, 1.3])
def test_differential_sharpe_is_zero_when_returns_do_not_vary(
    growth: float,
) -> None:
    days = 60
    close = 100.0 * growth ** np.arange(days)
    btc = ohlc(np.concatenate(([100.0], close[:-1])), close)
    env = _environment(days=days, btc=btc, episode_length=50, fee_rate=0.0)
    env.reset()

    results = _run(env, [1] * 50)

    # Identical returns leave only rounding noise in the variance, which the
    # variance floor must stop from being divided by.
    assert [reward for _, reward, _ in results] == [0.0] * 50
