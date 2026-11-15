"""Long-or-cash Gymnasium environment for BTC/ETH allocation."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from advisor.config import (
    WARMUP_DAYS,
    ExperimentConfig,
    RewardType,
    SlippageModel,
)
from advisor.costs import compute_costs, slippage_rates
from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv
from advisor.features.engineering import feature_columns

_ACTION_WEIGHTS = np.array(
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
    dtype=float,
)
_DSR_VARIANCE_FLOOR = 1e-8
# Returns observed before the differential Sharpe reward is switched on. The
# estimate divides by variance**1.5, so with only a few returns it is
# dominated by noise (rewards reached 1e8 on training data). 20 matches the
# 20-day volatility feature; it is a method detail fixed by the git commit.
DSR_BURN_IN = 20


class CryptoAllocEnv(gym.Env[np.ndarray, np.int64]):
    """Trade BTC/ETH using features known at the close of each UTC day.

    An action chosen at close ``t`` is filled at open ``t+1``. Holdings drift
    overnight before that fill and intraday afterwards. With ``w_t`` denoting
    risky weights at close ``t``, ``w*`` the new weights, ``c_t`` the fill
    cost, and ``C``/``O`` close/open prices, the portfolio gross return is

    ``[1 + w_t·(O[t+1]/C[t] - 1)] * (1 - c_t) *``
    ``[1 + w*·(C[t+1]/O[t+1] - 1)] - 1``.

    Cash is implicit in the uninvested weight. ``features`` must already be
    scaled with training-window statistics. ``market`` includes the OHLCV
    warm-up needed to calculate the configured trailing slippage rates.

    Every episode lasts exactly ``episode_length`` steps from a uniformly
    random start (or from the first row when ``random_start`` is false). There
    is no terminal state, so an episode only ever ends by truncation at the
    time limit, which lets learners keep bootstrapping from the final state.

    Both rewards use an exponential moving mean ``A`` and mean square ``B`` of
    net returns, updated with rate ``max(dsr_eta, 1/n)`` after ``n`` returns
    so the first values are plain sample moments. With variance
    ``B - A**2`` and return ``R``, the differential Sharpe ratio (Moody and
    Saffell) is ``[B(R - A) - A(R**2 - B)/2] / variance**1.5``, and is zero
    for the first ``DSR_BURN_IN`` steps. ``volatility_penalized_return`` is
    ``R - vol_penalty * sqrt(variance)``. Costs are already inside ``R``.
    """

    metadata: dict[str, list[str]] = {"render_modes": []}

    def __init__(
        self,
        features: pd.DataFrame,
        market: pd.DataFrame,
        *,
        fee_rate: float = 0.001,
        slippage_model: SlippageModel = "none",
        slippage_bps: float = 5.0,
        slippage_window: int = 30,
        reward_type: RewardType = "differential_sharpe",
        dsr_eta: float = 0.01,
        vol_penalty: float = 0.01,
        episode_length: int = 180,
        random_start: bool = True,
    ) -> None:
        super().__init__()
        self._validate_features(features)
        validate_ohlcv(market)
        if isinstance(fee_rate, bool) or not isinstance(
            fee_rate, (int, float)
        ):
            raise TypeError("fee_rate must be numeric")
        if not math.isfinite(fee_rate):
            raise ValueError("fee_rate must be finite")
        if not 0 <= fee_rate < 1:
            raise ValueError("fee_rate must be in [0, 1)")
        if isinstance(slippage_bps, bool) or not isinstance(
            slippage_bps, (int, float)
        ):
            raise TypeError("slippage_bps must be numeric")
        if not math.isfinite(slippage_bps) or slippage_bps < 0:
            raise ValueError("slippage_bps must be non-negative and finite")
        if (
            type(slippage_window) is not int
            or not 1 <= slippage_window <= WARMUP_DAYS
        ):
            raise ValueError(
                f"slippage_window must be an integer from 1 to {WARMUP_DAYS}"
            )
        if reward_type not in (
            "differential_sharpe",
            "volatility_penalized_return",
        ):
            raise ValueError(f"unsupported reward type: {reward_type}")
        if isinstance(dsr_eta, bool) or not isinstance(dsr_eta, (int, float)):
            raise TypeError("dsr_eta must be numeric")
        if not math.isfinite(dsr_eta) or not 0 < dsr_eta <= 1:
            raise ValueError("dsr_eta must be in (0, 1]")
        if isinstance(vol_penalty, bool) or not isinstance(
            vol_penalty, (int, float)
        ):
            raise TypeError("vol_penalty must be numeric")
        if not math.isfinite(vol_penalty) or vol_penalty < 0:
            raise ValueError("vol_penalty must be non-negative and finite")
        if type(episode_length) is not int or episode_length < 1:
            raise ValueError("episode_length must be a positive integer")
        if type(random_start) is not bool:
            raise TypeError("random_start must be a bool")
        if len(features) < 2:
            raise ValueError("features must contain at least two rows")
        if episode_length > len(features) - 1:
            raise ValueError(
                f"episode_length ({episode_length}) must not exceed "
                f"{len(features) - 1}, the steps the feature rows allow"
            )

        self._dates = pd.DatetimeIndex(features.index)
        self._features = features.to_numpy(dtype=np.float64, copy=True)
        self._market = self._aligned_market(market, self._dates)
        self._slippage = self._aligned_slippage(
            market,
            self._dates,
            slippage_model,
            slippage_bps,
            slippage_window,
        )
        self._fee_rate = float(fee_rate)
        self._reward_type = reward_type
        self._dsr_eta = float(dsr_eta)
        self._vol_penalty = float(vol_penalty)
        self._episode_length = episode_length
        self._random_start = random_start

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32
        )
        self._index = 0
        self._steps = 0
        self._weights = np.zeros(2, dtype=float)
        self._equity = 1.0
        self._mean_return = 0.0
        self._second_moment = 0.0
        self._return_count = 0

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        features: pd.DataFrame,
        market: pd.DataFrame,
        *,
        episode_length: int | None = None,
        random_start: bool = True,
    ) -> CryptoAllocEnv:
        """Build the environment from the hashed experiment config.

        ``episode_length`` overrides the config for evaluation slices, which
        are shorter than a training episode.
        """
        return cls(
            features,
            market,
            fee_rate=config.fee_rate,
            slippage_model=config.slippage_model,
            slippage_bps=config.slippage_bps,
            slippage_window=config.slippage_window,
            reward_type=config.reward,
            dsr_eta=config.dsr_eta,
            vol_penalty=config.vol_penalty,
            episode_length=(
                config.episode_length
                if episode_length is None
                else episode_length
            ),
            random_start=random_start,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        super().reset(seed=seed)
        if options:
            raise ValueError(f"unsupported reset options: {sorted(options)}")
        # The last start still leaves room for episode_length fills.
        last_start = len(self._dates) - 1 - self._episode_length
        self._index = (
            int(self.np_random.integers(0, last_start + 1))
            if self._random_start
            else 0
        )
        self._steps = 0
        self._weights = np.zeros(2, dtype=float)
        self._equity = 1.0
        self._mean_return = 0.0
        self._second_moment = 0.0
        self._return_count = 0
        return self._observation(), {
            "date": self._dates[self._index],
            "equity": self._equity,
        }

    def step(
        self, action: np.int64
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self._steps >= self._episode_length:
            raise RuntimeError("step called after the episode has ended")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action}")

        index = self._index
        desired_weights = _ACTION_WEIGHTS[int(action)].copy()
        close_today = self._market["close"][index]
        open_tomorrow = self._market["open"][index + 1]
        close_tomorrow = self._market["close"][index + 1]

        overnight_asset_factors = open_tomorrow / close_today
        overnight_factor = 1.0 + float(
            self._weights @ (overnight_asset_factors - 1.0)
        )
        weights_at_fill = self._weights * overnight_asset_factors
        weights_at_fill /= overnight_factor
        costs = compute_costs(
            weights_at_fill,
            desired_weights,
            self._fee_rate,
            self._slippage[index],
        )
        if costs.total >= 1:
            raise ValueError("trade costs must be less than portfolio value")

        intraday_asset_factors = close_tomorrow / open_tomorrow
        intraday_factor = 1.0 + float(
            desired_weights @ (intraday_asset_factors - 1.0)
        )
        portfolio_factor = (
            overnight_factor * (1.0 - costs.total) * intraday_factor
        )
        portfolio_return = portfolio_factor - 1.0
        self._equity *= portfolio_factor
        self._weights = desired_weights * intraday_asset_factors
        self._weights /= intraday_factor
        reward = self._reward(portfolio_return)

        self._index += 1
        self._steps += 1
        truncated = self._steps >= self._episode_length
        info: dict[str, object] = {
            "date": self._dates[self._index],
            "fill_date": self._dates[self._index],
            "fill_prices": {
                symbol: float(open_tomorrow[position])
                for position, symbol in enumerate(MARKET_SYMBOLS)
            },
            "portfolio_return": portfolio_return,
            "turnover": costs.turnover,
            "fee": costs.fee,
            "slippage": costs.slippage,
            "equity": self._equity,
            "weights": self._weights.copy(),
        }
        return self._observation(), reward, False, truncated, info

    def _reward(self, portfolio_return: float) -> float:
        mean = self._mean_return
        second_moment = self._second_moment
        count = self._return_count
        variance = max(second_moment - mean**2, 0.0)
        if self._reward_type == "differential_sharpe":
            if count < DSR_BURN_IN or variance <= _DSR_VARIANCE_FLOOR:
                reward = 0.0
            else:
                numerator = second_moment * (portfolio_return - mean) - (
                    0.5 * mean * (portfolio_return**2 - second_moment)
                )
                reward = numerator / variance**1.5
        else:
            reward = portfolio_return - self._vol_penalty * math.sqrt(variance)

        # The 1/n rate makes the first moments plain sample averages.
        rate = max(self._dsr_eta, 1.0 / (count + 1))
        self._mean_return = mean + rate * (portfolio_return - mean)
        self._second_moment = second_moment + rate * (
            portfolio_return**2 - second_moment
        )
        self._return_count = count + 1
        return float(reward)

    def _observation(self) -> np.ndarray:
        cash_weight = 1.0 - float(self._weights.sum())
        observation = np.concatenate(
            (self._features[self._index], [cash_weight], self._weights)
        )
        return observation.astype(np.float32)

    @staticmethod
    def _validate_features(features: pd.DataFrame) -> None:
        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a DataFrame")
        if features.empty:
            raise ValueError("features must contain at least two rows")
        if list(features.columns) != feature_columns():
            raise ValueError("features must contain the 12 market columns")
        if not isinstance(features.index, pd.DatetimeIndex):
            raise ValueError("features must have a DatetimeIndex")
        if (
            features.index.tz is None
            or str(features.index.tz) != "UTC"
            or not features.index.equals(features.index.normalize())
        ):
            raise ValueError("feature timestamps must be UTC midnight")
        if (
            features.index.has_duplicates
            or not features.index.is_monotonic_increasing
        ):
            raise ValueError("feature timestamps must be unique and ordered")
        if not features.index.equals(
            pd.date_range(features.index[0], features.index[-1], freq="D")
        ):
            raise ValueError(
                "feature timestamps must be consecutive daily bars"
            )
        if not np.isfinite(features.to_numpy(dtype=float)).all():
            raise ValueError("features must be finite")

    @staticmethod
    def _aligned_market(
        market: pd.DataFrame, dates: pd.DatetimeIndex
    ) -> dict[str, np.ndarray]:
        prices: dict[str, np.ndarray] = {}
        for field in ("open", "close"):
            columns = []
            for symbol in MARKET_SYMBOLS:
                coin = (
                    market.loc[market["symbol"] == symbol]
                    .set_index("timestamp")
                    .sort_index()
                )
                values = coin[field].reindex(dates).to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"market data does not cover every feature date: "
                        f"{symbol} {field}"
                    )
                columns.append(values)
            prices[field] = np.column_stack(columns)
        return prices

    @staticmethod
    def _aligned_slippage(
        market: pd.DataFrame,
        dates: pd.DatetimeIndex,
        model: SlippageModel,
        fixed_bps: float,
        window: int,
    ) -> np.ndarray:
        columns = []
        for symbol in MARKET_SYMBOLS:
            coin = (
                market.loc[market["symbol"] == symbol]
                .set_index("timestamp")
                .sort_index()
            )
            rates = slippage_rates(
                coin["high"],
                coin["low"],
                model,
                fixed_bps=fixed_bps,
                window=window,
            )
            values = rates.reindex(dates).to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(
                    f"slippage rates are undefined for {symbol} feature dates"
                )
            columns.append(values)
        return np.column_stack(columns)
