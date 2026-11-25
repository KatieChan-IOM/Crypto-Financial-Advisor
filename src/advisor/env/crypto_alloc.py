"""Long-or-cash Gymnasium environment for BTC/ETH allocation."""

from __future__ import annotations

import math
from collections import deque

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from advisor.config import EnvSettings, ExperimentConfig, SlippageModel
from advisor.costs import slippage_rates
from advisor.data.validation import MARKET_SYMBOLS, validate_ohlcv
from advisor.execution import ACTION_WEIGHTS, execute_trade_step
from advisor.features.engineering import feature_columns

ACTION_COUNT = len(ACTION_WEIGHTS)
# Cash plus one weight per coin, appended to the scaled market features.
HOLDING_COUNT = len(MARKET_SYMBOLS) + 1
OBSERVATION_SIZE = len(feature_columns()) + HOLDING_COUNT


def uniform_coverage_bounds(
    n_steps: int, length: int, shortest: int
) -> tuple[int, int]:
    """Return the inclusive range of virtual starts for uniform coverage.

    An episode of up to length steps is placed by a virtual start v, which
    may lie before the first step of the data (v < 0) or leave fewer than
    length steps before the end. It covers steps v to v + length - 1,
    clipped to the n_steps steps that exist (see episode_span). Allowing v
    from -(length - shortest) to n_steps - shortest makes every episode at
    least shortest steps long, and every step covered by exactly length
    virtual starts, except the first and last shortest - 1 steps, which
    slightly fewer reach (at worst length - shortest + 1) because shorter
    episodes are not allowed. With shortest 1 the coverage of every step is
    exactly equal. A full-length episode is shortest = length, which gives
    the range 0 to n_steps - length.
    """
    return -(length - shortest), n_steps - shortest


def episode_span(
    virtual_start: int, n_steps: int, length: int
) -> tuple[int, int]:
    """Return (first step, number of steps) of the episode at virtual_start.

    The episode covers steps virtual_start to virtual_start + length - 1,
    clipped to the n_steps steps from 0 to n_steps - 1, so near either end of
    the data it is shorter than length.
    """
    first = max(virtual_start, 0)
    return first, min(virtual_start + length, n_steps) - first


class CryptoAllocEnv(gym.Env[np.ndarray, np.int64]):
    """Trade BTC/ETH using features known at the close of each UTC day.

    An action chosen at close t is filled at open t+1, or fill_delay days
    later when that setting is positive (open t+2 for 1): the order then
    waits in a queue, the portfolio is held (and drifts) until the first one
    is due, and the observation shows only the weights actually held, not
    the orders waiting to fill. Holdings drift
    overnight before that fill and intraday afterwards. With w_t denoting
    risky weights at close t, w* the new weights, c_t the fill
    cost, and C/O close/open prices, the portfolio gross return is

    [1 + w_t·(O[t+1]/C[t] - 1)] * (1 - c_t) *
    [1 + w*·(C[t+1]/O[t+1] - 1)] - 1.

    Cash is implicit in the uninvested weight. features must already be
    scaled with training-window statistics. market includes the OHLCV
    warm-up needed to calculate the configured trailing slippage rates.

    An observation holds the scaled features of the current day, which use
    data up to that day's close only, followed by the cash, BTC and ETH
    weights at that close. The four discrete actions are cash, 100% BTC, 100%
    ETH and 50/50, so the portfolio is never short or leveraged. Every
    episode starts in cash.

    Every episode lasts episode_length steps from a random start (or from
    the first row when random_start is false), except under
    episode_sampling "uniform_coverage", where the episodes at the two data
    edges are shorter (at least dsr_burn_in + 1 steps) so that every step of
    the data is equally likely to be visited; with the default "full_length"
    sampling the first and last rows are visited far less than the middle
    (see uniform_coverage_bounds). There
    is no terminal state, so an episode only ever ends by truncation at the
    time limit, which lets learners keep bootstrapping from the final state.
    The last feature row is only observed, never acted on, so n feature
    rows allow n - 1 steps.

    Both rewards use an exponential moving mean A and mean square B of
    net returns, updated with rate max(dsr_eta, 1/n) after n returns
    so the first values are plain sample moments. With variance
    B - A**2 and return R, the differential Sharpe ratio (Moody and
    Saffell) is [B(R - A) - A(R**2 - B)/2] / variance**1.5. It is zero for
    the first dsr_burn_in steps, and whenever the variance is at most
    dsr_variance_floor (the ratio divides by variance**1.5, and B - A**2 is
    only rounding noise when the returns hardly vary). Both are settings,
    so the config hash identifies them. volatility_penalized_return is
    R - vol_penalty * sqrt(variance). net_log_return is log(1 + R), plain
    wealth growth with no risk adjustment and no use of the moments.
    Costs are already inside R.
    The moments restart with every episode and are not part of the
    observation.

    Fees, slippage, reward and episode length come from settings, which is
    the only way to configure them; from_config builds it from the hashed
    experiment config.
    """

    metadata: dict[str, list[str]] = {"render_modes": []}

    def __init__(
        self,
        features: pd.DataFrame,
        market: pd.DataFrame,
        *,
        settings: EnvSettings | None = None,
        random_start: bool = True,
    ) -> None:
        """Validate the inputs and align prices and slippage to the features.

        features has one row per UTC day (consecutive, indexed by midnight
        timestamps) and the columns of feature_columns. market is long
        OHLCV data for BTC and ETH that covers every feature date and, for
        corwin_schultz slippage, enough earlier days to fill its window.
        settings defaults to EnvSettings().

        Raises TypeError for a non-bool random_start or a non-frame
        features, and ValueError for any other invalid input,
        including an episode_length the feature rows cannot hold.
        """
        super().__init__()
        self._validate_features(features)
        validate_ohlcv(market)
        settings = EnvSettings() if settings is None else settings
        if type(random_start) is not bool:
            raise TypeError("random_start must be a bool")
        if len(features) < 2:
            raise ValueError("features must contain at least two rows")
        # Each step moves one row forward and the last row is the final
        # observation, so n rows allow n - 1 steps.
        if settings.episode_length > len(features) - 1:
            raise ValueError(
                f"episode_length ({settings.episode_length}) must not exceed "
                f"{len(features) - 1}, the steps the feature rows allow"
            )

        self._dates = pd.DatetimeIndex(features.index)
        self._features = features.to_numpy(dtype=np.float64, copy=True)
        self._market = self._aligned_market(market, self._dates)
        self._slippage = self._aligned_slippage(
            market,
            self._dates,
            settings.slippage_model,
            settings.slippage_bps,
            settings.slippage_window,
        )
        self._fee_rate = float(settings.fee_rate)
        self._fill_delay = settings.fill_delay
        self._reward_type = settings.reward
        self._dsr_eta = float(settings.dsr_eta)
        self._dsr_burn_in = settings.dsr_burn_in
        self._dsr_variance_floor = float(settings.dsr_variance_floor)
        self._vol_penalty = float(settings.vol_penalty)
        self._episode_length = settings.episode_length
        # Under uniform coverage the shortest episode still has one rewarded
        # step: the reward is silent for dsr_burn_in steps. It never exceeds
        # a full episode, where the two sampling modes coincide.
        self._shortest_episode = min(
            settings.dsr_burn_in + 1, settings.episode_length
        )
        self._episode_sampling = settings.episode_sampling
        self._random_start = random_start

        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBSERVATION_SIZE,),
            dtype=np.float32,
        )
        self._index = 0
        self._steps = 0
        self._length = settings.episode_length
        self._weights = np.zeros(2, dtype=float)
        self._pending: deque[tuple[np.ndarray, np.ndarray]] = deque()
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

        This is how hashed runs create environments, so every setting that
        affects results comes from config and is covered by its hash.
        episode_length overrides the config for evaluation slices, which
        are shorter than a training episode; it does not change the hash.
        """
        return cls(
            features,
            market,
            settings=config.env_settings(episode_length=episode_length),
            random_start=random_start,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Start a new episode in cash and return its first observation.

        With random_start the episode begins at a random feature row, drawn
        by the configured episode_sampling: full_length draws a start that
        leaves room for a whole episode_length steps, so every episode is
        full; uniform_coverage draws so that every step of the data is
        equally likely to be visited, which makes episodes at the two data
        edges shorter (never fewer than dsr_burn_in + 1 steps). Without
        random_start it begins at the first row and lasts episode_length
        steps. seed reseeds the environment's generator; options is not
        supported and must be empty. The info holds date (the UTC day of the
        observation, whose close the first action is chosen at) and equity
        (1.0).
        """
        super().reset(seed=seed)
        if options:
            raise ValueError(f"unsupported reset options: {sorted(options)}")
        steps_available = len(self._dates) - 1
        self._length = self._episode_length
        self._index = 0
        if self._random_start and self._episode_sampling == "full_length":
            # Starts stop early enough that every episode still has room for
            # episode_length fills, so none runs off the end of the data.
            last_start = steps_available - self._episode_length
            self._index = int(self.np_random.integers(0, last_start + 1))
        elif self._random_start:
            low, high = uniform_coverage_bounds(
                steps_available, self._episode_length, self._shortest_episode
            )
            self._index, self._length = episode_span(
                int(self.np_random.integers(low, high + 1)),
                steps_available,
                self._episode_length,
            )
        self._steps = 0
        self._weights = np.zeros(2, dtype=float)
        self._pending.clear()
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
        """Fill action at the next open and advance one day.

        action is chosen at the close of the current day and filled at
        the next day's open. Returns the next observation, the reward,
        terminated (always false), truncated (true on the last step
        of the episode) and an info dict:

        * date, fill_date: the UTC day just reached. It is both the
          day of the new observation and the day of the fill.
        * fill_prices: open price of each symbol at the fill.
        * portfolio_return: net return from the old close to the new one,
          after fee and slippage.
        * turnover: sum of the absolute weight changes at the fill.
        * fee, slippage: costs as fractions of portfolio value.
        * equity: portfolio value, starting at 1.0 at reset.
        * weights: risky [BTC, ETH] weights at the new close, after
          the day's drift; the rest is cash.

        Raises RuntimeError once the episode has ended and ValueError
        for an invalid action.
        """
        if self._steps >= self._length:
            raise RuntimeError("step called after the episode has ended")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action}")

        index = self._index
        desired_weights = ACTION_WEIGHTS[int(action)].copy()
        close_today = self._market["close"][index]
        open_tomorrow = self._market["open"][index + 1]
        close_tomorrow = self._market["close"][index + 1]
        # The order is queued with the slippage rates known at today's
        # close, the last data available when it was chosen. With no delay it
        # leaves the queue at once and fills at tomorrow's open; with a delay
        # it fills that many steps later, and until the first order is due
        # the portfolio is held (and drifts) without trading.
        self._pending.append((desired_weights, self._slippage[index]))
        if len(self._pending) > self._fill_delay:
            target, spreads = self._pending.popleft()
        else:
            target, spreads = None, self._slippage[index]
        execution = execute_trade_step(
            self._weights,
            target,
            close_today,
            open_tomorrow,
            close_tomorrow,
            self._fee_rate,
            spreads,
        )
        portfolio_return = execution.portfolio_return
        self._equity *= 1.0 + portfolio_return
        # Carried as shares of the portfolio's current value, which the
        # execution renormalises after the drift.
        self._weights = execution.weights_at_close
        reward = self._reward(portfolio_return)

        self._index += 1
        self._steps += 1
        # Truncation, not termination: the episode stops because of the time
        # limit, not because the market state is final, so SB3 bootstraps the
        # value of the last observation instead of treating it as worth zero.
        truncated = self._steps >= self._length
        info: dict[str, object] = {
            "date": self._dates[self._index],
            "fill_date": self._dates[self._index],
            "fill_prices": {
                symbol: float(open_tomorrow[position])
                for position, symbol in enumerate(MARKET_SYMBOLS)
            },
            "portfolio_return": portfolio_return,
            "turnover": execution.costs.turnover,
            "fee": execution.costs.fee,
            "slippage": execution.costs.slippage,
            "equity": self._equity,
            "weights": self._weights.copy(),
        }
        return self._observation(), reward, False, truncated, info

    def _reward(self, portfolio_return: float) -> float:
        """Return the reward for a net return and update the moments.

        The reward uses the moments of the returns *before* this one, as in
        the differential Sharpe derivation, and the moments are updated
        afterwards. The variance is the exponentially weighted B - A**2,
        floored at zero against rounding.
        """
        mean = self._mean_return
        second_moment = self._second_moment
        count = self._return_count
        variance = max(second_moment - mean**2, 0.0)
        if self._reward_type == "differential_sharpe":
            # Burn-in and floor: with few or near-constant returns the
            # variance estimate is unreliable and the ratio explodes.
            if (
                count < self._dsr_burn_in
                or variance <= self._dsr_variance_floor
            ):
                reward = 0.0
            else:
                # First-order change of the Sharpe ratio A / sqrt(B - A**2)
                # per unit update rate, before dividing by variance**1.5:
                # B * dA - A * dB / 2 with dA = R - A and dB = R**2 - B.
                numerator = second_moment * (portfolio_return - mean) - (
                    0.5 * mean * (portfolio_return**2 - second_moment)
                )
                reward = numerator / variance**1.5
        elif self._reward_type == "net_log_return":
            # Plain wealth growth, already net of costs. The return is above
            # -1 (costs are below the portfolio's value), so the log exists.
            reward = math.log1p(portfolio_return)
        else:
            reward = portfolio_return - self._vol_penalty * math.sqrt(variance)

        # The 1/n rate makes the first moments plain sample averages instead
        # of anchoring them to the zero they start from; it falls below
        # dsr_eta only after 1 / dsr_eta returns.
        rate = max(self._dsr_eta, 1.0 / (count + 1))
        self._mean_return = mean + rate * (portfolio_return - mean)
        self._second_moment = second_moment + rate * (
            portfolio_return**2 - second_moment
        )
        self._return_count = count + 1
        return float(reward)

    def _observation(self) -> np.ndarray:
        """Return today's scaled features, then the cash and risky weights."""
        # Cash is derived rather than stored so it cannot disagree with the
        # weights; fully invested it may be a rounding error away from zero.
        cash_weight = 1.0 - float(self._weights.sum())
        observation = np.concatenate(
            (self._features[self._index], [cash_weight], self._weights)
        )
        return observation.astype(np.float32)

    @staticmethod
    def _validate_features(features: pd.DataFrame) -> None:
        """Raise unless features is a finite, consecutive UTC-day frame.

        The checks run in an order that lets later ones assume earlier ones:
        normalize needs a DatetimeIndex and the consecutive-day test
        only makes sense for a unique, ordered index.
        """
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
        """Return open and close prices as (len(dates), 2) arrays.

        Columns follow MARKET_SYMBOLS. A feature date missing from the
        market becomes NaN on reindexing, which is reported as an error.
        """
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
        """Return each asset's slippage rate on each feature date.

        The result has shape (len(dates), 2) with columns in
        MARKET_SYMBOLS order. Rates are fractions of the traded weight
        and use bars up to the close of their own date. They are computed on
        the whole market so the trailing window can reach into the warm-up
        bars before the first feature date; a date whose window is not yet
        full is reported as an error.
        """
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
            # NaN means a trailing window that is not full yet on a feature
            # date (too little warm-up). A negative rate would turn a trade
            # cost into a rebate, so neither may reach the environment.
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(
                    f"slippage rates are undefined for {symbol} feature dates"
                )
            columns.append(values)
        return np.column_stack(columns)
