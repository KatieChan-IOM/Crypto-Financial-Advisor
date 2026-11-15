"""Gymnasium allocation environment timing, costs, rewards and episodes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from advisor.config import RewardType, load_config
from advisor.costs import corwin_schultz_spread
from advisor.env import CryptoAllocEnv
from advisor.env import crypto_alloc as crypto_alloc_module
from advisor.features import FoldScaler, compute_features
from advisor.features.engineering import WARMUP_DAYS, feature_columns

SYMBOLS = ("BTC/USDT", "ETH/USDT")
START = "2017-10-16"
CONFIG_PATH = Path(__file__).parents[1] / "configs" / "proto.yaml"


def _ohlc(open_, close, widen=0.01) -> dict[str, np.ndarray]:
    open_ = np.asarray(open_, dtype=float)
    close = np.asarray(close, dtype=float)
    return {
        "open": open_,
        "high": np.maximum(open_, close) * (1 + widen),
        "low": np.minimum(open_, close) * (1 - widen),
        "close": close,
    }


def _market(timestamps, btc, eth) -> pd.DataFrame:
    frames = [
        pd.DataFrame(
            {
                "timestamp": timestamps,
                "symbol": symbol,
                **bars,
                "volume": 100.0,
            }
        )
        for symbol, bars in zip(SYMBOLS, (btc, eth), strict=True)
    ]
    return pd.concat(frames, ignore_index=True)


def _zero_features(timestamps) -> pd.DataFrame:
    return pd.DataFrame(
        np.zeros((len(timestamps), 12)),
        index=timestamps,
        columns=feature_columns(),
    )


def _random_market(days: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(START, periods=days, freq="D", tz="UTC")
    bars = []
    for _ in SYMBOLS:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, days)))
        open_ = np.concatenate(([100.0], close[:-1]))
        bars.append(_ohlc(open_, close, rng.uniform(0.002, 0.03, days)))
    return _market(timestamps, *bars)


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
    timestamps = pd.date_range(START, periods=days, freq="D", tz="UTC")
    close = 100.0 * 1.1 ** np.arange(days)
    btc = btc or _ohlc(np.concatenate(([100.0], close[:-1])), close)
    eth = eth or _ohlc(np.full(days, 50.0), np.full(days, 50.0))
    settings = {
        "fee_rate": 0.001,
        "slippage_model": "none",
        "dsr_eta": 0.02,
        **settings,
    }
    return CryptoAllocEnv(
        _zero_features(timestamps),
        _market(timestamps, btc, eth),
        episode_length=days - 1 if episode_length is None else episode_length,
        random_start=random_start,
        **settings,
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
    env = _environment(btc=_ohlc(opens, close))
    env.reset()

    _, _, _, _, info = env.step(1)

    assert info["fill_prices"]["BTC/USDT"] == 120.0
    assert info["portfolio_return"] == pytest.approx((110 / 120) * 0.999 - 1)
    assert info["fee"] == pytest.approx(0.001)
    assert info["equity"] == pytest.approx((110 / 120) * 0.999)


def test_costs_are_subtracted_before_the_reward() -> None:
    env = _environment(
        reward_type="volatility_penalized_return", vol_penalty=0.0
    )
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
    btc = _ohlc([100, 110, 121, 121], [100, 121, 121, 121])
    eth = _ohlc([50, 50, 44, 44], [50, 40, 44, 44])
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
    original = _random_market(days, seed=1)
    changed = original.copy()
    later = changed["timestamp"] > original["timestamp"].iloc[last_day]
    # Replace everything after the last compared day with a different market.
    changed.loc[later] = _random_market(days, seed=2).loc[later].to_numpy()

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
            slippage_model="corwin_schultz",
            slippage_window=5,
            episode_length=len(scaled) - 1,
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
    market = _random_market(days, seed=3)
    dates = pd.date_range(START, periods=days, freq="D", tz="UTC")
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
            _zero_features(dates[decision:]),
            frame,
            slippage_model="corwin_schultz",
            slippage_window=window,
            episode_length=1,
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
        market = _random_market(260, seed=seed)
        dates = pd.date_range(START, periods=260, freq="D", tz="UTC")
        env = CryptoAllocEnv(
            _zero_features(dates[60:]),
            market,
            slippage_model="corwin_schultz",
            dsr_eta=0.01,
            episode_length=120,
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
            reward_type="volatility_penalized_return",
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
    assert all(p <= r + 1e-15 for p, r in zip(penalised, returns))
    assert any(p < r - 1e-6 for p, r in zip(penalised, returns))


@pytest.mark.parametrize(
    "reward_type", ["differential_sharpe", "volatility_penalized_return"]
)
def test_reward_variants_remain_finite(reward_type: RewardType) -> None:
    env = _environment(reward_type=reward_type)
    env.reset()

    rewards = [r for _, r, _ in _run(env, [i % 4 for i in range(7)])]

    assert np.isfinite(rewards).all()


def test_every_episode_has_the_configured_length_and_is_truncated() -> None:
    days, length = 30, 10
    env = _environment(days=days, episode_length=length, random_start=True)
    dates = pd.date_range(START, periods=days, freq="D", tz="UTC")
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
    market = _random_market(150, seed=5)
    dates = pd.date_range(START, periods=150, freq="D", tz="UTC")
    features = _zero_features(dates[60:])
    explicit = CryptoAllocEnv(
        features,
        market,
        fee_rate=0.002,
        slippage_model="fixed_bps",
        slippage_bps=7.0,
        slippage_window=10,
        reward_type="volatility_penalized_return",
        dsr_eta=0.05,
        vol_penalty=2.0,
        episode_length=25,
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
