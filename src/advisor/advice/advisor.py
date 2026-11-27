"""One day's advice from a saved policy, in terms a non-expert can check.

The advisor answers "what should I hold tomorrow, and why?" for a decision
day in a fold's validation slice:

* The recommendation is the policy's own deterministic action, after
  following its advice from the first validation day, so the holding it
  starts from is the one a user who had followed it would have.
* The contrast is the policy's next most likely action, so the advice reads
  "X rather than Y" (Miller, 2019).
* The reasons come from an occlusion check over seven concepts: recent
  trend, volatility and trading activity for each coin separately, plus the
  current holding. Each is reset in turn to its training average (all cash
  for the holding), and the concepts whose removal most lowers the chosen
  action's probability are named. Concepts are per coin so that a reason
  names the coin whose features were actually reset: a shared "trading
  activity" concept could be supported by ETH's volume while the text
  described BTC's. If no concept lowers the probability, the advice is
  flagged as low confidence rather than given an invented reason.
* The track record covers only days up to and including the decision day,
  after fees and slippage, beside buy-and-hold BTC on the same days and
  costs.

Days in the sealed test block are refused, so the advisor can never show
test data. This module only reports what a policy does; it never trains,
selects or scores one. The grouped-SHAP explainer planned for the final
system replaces the occlusion check, which is its cheaper single-removal
version.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from advisor.baselines import ExecutionSettings, buy_and_hold_btc
from advisor.config import ExperimentConfig
from advisor.data.window import DataWindow
from advisor.env import (
    ACTION_COUNT,
    HOLDING_COUNT,
    OBSERVATION_SIZE,
    CryptoAllocEnv,
)
from advisor.eval import calculate_metrics
from advisor.features.engineering import feature_columns
from advisor.training.fold import TrainingData

# What each action index means, in the order of ACTION_WEIGHTS.
ACTION_LABELS = ("cash", "BTC", "ETH", "50/50 BTC and ETH")
_ADVICE_PHRASES = (
    "Hold cash",
    "Hold BTC",
    "Hold ETH",
    "Hold a 50/50 mix of BTC and ETH",
)
_CONTRAST_PHRASES = ("cash", "BTC", "ETH", "a 50/50 mix")
_COINS = ("BTC", "ETH")
# The market themes, each split per coin, and the feature-name suffix that
# selects a theme's columns. The words describe a value against training.
_MARKET_THEMES = (
    ("recent trend", "_ret_", "recent trend", "stronger", "weaker"),
    ("volatility", "_vol_20d", "volatility", "higher", "lower"),
    (
        "trading activity",
        "_volume_change",
        "trading volume",
        "higher",
        "lower",
    ),
)
HOLDING_CONCEPT = "current holding"
# Explanation concepts in observation order: each coin's three market
# themes, then the holding.
CONCEPTS = (
    *(f"{coin} {theme[0]}" for coin in _COINS for theme in _MARKET_THEMES),
    HOLDING_CONCEPT,
)
# The wording every screen shows (Preliminary Report, Section 3.6).
RISK_WARNING = (
    "This is an educational prototype, not financial advice. Cryptoassets "
    "are high-risk and you could lose all the money you invest. Past "
    "performance does not predict future results."
)
# How many concepts a reason may name: the strongest, and one more.
_MAX_REASONS = 2
# A probability gap below this between the advice and its alternative is
# reported as a close call, so a near-tie is never presented as a firm view.
CLOSE_CALL_GAP = 0.10


@dataclass(frozen=True)
class Reason:
    """One concept behind a recommendation.

    importance is the fall in the chosen action's probability when the
    concept is reset to its training average (positive means the concept
    supports the advice); text describes the concept's value today, as a
    clause such as "ETH's trading volume is lower than its training-period
    average".
    """

    concept: str
    importance: float
    text: str


@dataclass(frozen=True)
class TrackRecord:
    """Results of following the advisor, beside buy-and-hold BTC.

    Both cover the same days: start is the first day a return is earned
    (the first fill, the validation start), and the record runs to the
    close of the decision day, after the configured fees, slippage
    and fill delay. Returns are compounded and drawdowns are the worst
    peak-to-trough falls, all as fractions (a drawdown is never positive).
    """

    start: pd.Timestamp
    days: int
    advisor_return: float
    advisor_max_drawdown: float
    btc_return: float
    btc_max_drawdown: float


@dataclass(frozen=True)
class Advice:
    """Everything the advisor says about one decision day.

    Attributes:
        action: Decided at the close of date, filled at the next open (or
            later under a fill delay).
        probabilities: The policy's probability for each action, by index.
        alternative: The most likely other action.
        holding: [cash, BTC, ETH] weights held at the close.
        low_confidence: True when no concept supports the advice; reasons
            is then empty.
        track_record: None on the first validation day (no history yet).
    """

    date: pd.Timestamp
    action: int
    alternative: int
    probabilities: tuple[float, ...]
    holding: tuple[float, ...]
    reasons: tuple[Reason, ...]
    importance: dict[str, float]
    low_confidence: bool
    track_record: TrackRecord | None


def concept_groups(columns: list[str]) -> dict[str, tuple[int, ...]]:
    """Map the observation's 15 entries to the seven explanation concepts.

    Each coin's return windows form its "recent trend", its 20-day
    volatility its "volatility" and its volume change its "trading
    activity"; the three holding weights form "current holding". Keys
    follow CONCEPTS.

    Args:
        columns: The 12 market feature names in observation order; the
            three holding weights follow them.

    Raises:
        ValueError: Unless the groups cover every observation entry exactly
            once, so a renamed, added or missing feature is caught.
    """
    groups: dict[str, tuple[int, ...]] = {}
    for coin in _COINS:
        prefix = f"{coin.lower()}_"
        for theme, suffix, *_ in _MARKET_THEMES:
            groups[f"{coin} {theme}"] = tuple(
                index
                for index, name in enumerate(columns)
                if name.startswith(prefix) and suffix in name
            )
    groups[HOLDING_CONCEPT] = tuple(
        range(len(columns), len(columns) + HOLDING_COUNT)
    )
    indices = sorted(index for group in groups.values() for index in group)
    if indices != list(range(OBSERVATION_SIZE)) or any(
        not group for group in groups.values()
    ):
        raise ValueError(
            "the concepts must cover every observation entry exactly once"
        )
    return groups


def concept_baseline() -> np.ndarray:
    """Return the 'concept removed' values: training averages and all cash.

    Scaled features are zero at their training mean; the holding entries
    are [cash, BTC, ETH] weights, set to all cash.
    """
    baseline = np.zeros(len(feature_columns()) + HOLDING_COUNT, dtype=float)
    baseline[len(feature_columns())] = 1.0
    return baseline


def policy_probabilities(model: PPO, observations: np.ndarray) -> np.ndarray:
    """Return the policy's action probabilities, one row per observation.

    Raises:
        TypeError: If the policy is not categorical (discrete actions).
        ValueError: Unless the result is a finite (rows, 4) array.
    """
    tensor = torch.as_tensor(
        np.atleast_2d(observations), dtype=torch.float32, device=model.device
    )
    with torch.inference_mode():
        distribution = model.policy.get_distribution(tensor).distribution
        if not isinstance(distribution, torch.distributions.Categorical):
            raise TypeError("expected a categorical (discrete-action) policy")
        probabilities = distribution.probs.detach().cpu().numpy()
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != ACTION_COUNT
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("the policy returned invalid action probabilities")
    return np.asarray(probabilities, dtype=float)


def occlusion_importance(
    probabilities: Callable[[np.ndarray], np.ndarray],
    observation: np.ndarray,
    baseline: np.ndarray,
    groups: dict[str, tuple[int, ...]],
    action: int,
) -> dict[str, float]:
    """Return how much each concept supports action, by removing it.

    A concept's importance is the action's probability on observation minus
    its probability with that concept's entries set to baseline (training
    average, all cash). All concepts are scored in one call. This is the
    single-removal version of the grouped Shapley values in
    advisor.advice.shapley, which also average over the other concepts.

    Args:
        probabilities: Maps (rows, 15) observations to (rows, 4) action
            probabilities.

    Raises:
        ValueError: For mismatched or non-finite vectors.
    """
    observation = np.asarray(observation, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    if (
        observation.ndim != 1
        or observation.shape != baseline.shape
        or not np.isfinite(observation).all()
        or not np.isfinite(baseline).all()
    ):
        raise ValueError("observation and baseline must be matching vectors")
    batch = np.tile(observation, (len(groups) + 1, 1))
    for row, indices in enumerate(groups.values(), start=1):
        batch[row, list(indices)] = baseline[list(indices)]
    chosen = np.asarray(probabilities(batch), dtype=float)[:, action]
    return {
        concept: float(chosen[0] - chosen[row])
        for row, concept in enumerate(groups, start=1)
    }


def advice_dates(data: TrainingData) -> pd.DatetimeIndex:
    """Return the decision days the advisor can advise on.

    These are the validation decision days: every validation feature row
    but the last, which is only ever observed (its fill would fall after
    the validation block).
    """
    return pd.DatetimeIndex(data.validation_features.index[:-1])


def check_advice_date(
    day: date | datetime | str,
    config: ExperimentConfig,
    data: TrainingData,
) -> pd.Timestamp:
    """Return day as a UTC-midnight timestamp, if the advisor may use it.

    Raises:
        ValueError: For a day in the sealed test block (also checked by the
            data guard) or outside the validation decision days; the
            message names the days available.
    """
    timestamp = pd.Timestamp(day)
    timestamp = (
        timestamp.tz_localize("UTC")
        if timestamp.tzinfo is None
        else timestamp.tz_convert("UTC")
    ).normalize()
    test_start = config.window.test_start
    if timestamp.date() >= test_start:
        raise ValueError(
            f"{_long_date(timestamp)} is in the sealed test period, which "
            f"starts on {_long_date(pd.Timestamp(test_start))}; the prototype "
            "never gives advice there"
        )
    DataWindow(config.phase, test_start).ensure_allowed(timestamp.date())
    days = advice_dates(data)
    if timestamp not in days:
        raise ValueError(
            "advice is available for the validation days "
            f"{_long_date(days[0])} to {_long_date(days[-1])}; "
            f"{_long_date(timestamp)} is outside them"
        )
    return timestamp


def recommend(
    model: PPO,
    config: ExperimentConfig,
    data: TrainingData,
    day: date | datetime | str,
) -> Advice:
    """Return the advisor's advice for the close of day.

    The policy is followed deterministically from the first validation
    decision up to day, so the advice starts from the holding a follower
    would have, and the track record uses no data after day's close.

    Raises:
        ValueError: For a day the advisor may not use (see
            check_advice_date).
    """
    timestamp = check_advice_date(day, config, data)
    # check_advice_date guarantees the day is one of the decision days.
    step = int(np.flatnonzero(advice_dates(data) == timestamp)[0])
    observation, past = _follow_policy(model, config, data, step)

    probabilities = policy_probabilities(model, observation)[0]
    predicted, _ = model.predict(observation, deterministic=True)
    action = int(np.asarray(predicted).item())
    ranked = [int(index) for index in np.argsort(-probabilities)]
    alternative = next(index for index in ranked if index != action)

    groups = concept_groups(feature_columns())
    importance = occlusion_importance(
        lambda rows: policy_probabilities(model, rows),
        observation,
        concept_baseline(),
        groups,
        action,
    )
    holding = tuple(float(value) for value in observation[-HOLDING_COUNT:])
    supporting = sorted(
        (item for item in importance.items() if item[1] > 0),
        key=lambda item: item[1],
        reverse=True,
    )[:_MAX_REASONS]
    reasons = tuple(
        Reason(
            concept=concept,
            importance=value,
            text=_describe(concept, observation, groups, holding),
        )
        for concept, value in supporting
    )
    return Advice(
        date=timestamp,
        action=action,
        alternative=alternative,
        probabilities=tuple(float(value) for value in probabilities),
        holding=holding,
        reasons=reasons,
        importance=importance,
        low_confidence=not reasons,
        track_record=_track_record(config, data, step, past),
    )


def format_advice(advice: Advice) -> str:
    """Render advice as the plain-English text the user reads."""
    action, alternative = advice.action, advice.alternative
    lines = [
        f"Advice for {_long_date(advice.date)}, decided at that day's close "
        "and traded at the next open.",
        "",
        f"Recommendation: {_ADVICE_PHRASES[action]} rather than "
        f"{_CONTRAST_PHRASES[alternative]}.",
        f"The model gives {ACTION_LABELS[action]} "
        f"{advice.probabilities[action]:.0%} and "
        f"{ACTION_LABELS[alternative]} "
        f"{advice.probabilities[alternative]:.0%} (the next most likely)"
        + (
            ", so this is a close call."
            if advice.probabilities[action] - advice.probabilities[alternative]
            < CLOSE_CALL_GAP
            else "."
        ),
    ]
    if advice.low_confidence:
        lines.append(
            "Why: LOW CONFIDENCE. Removing no single factor lowers the "
            "model's preference, so no reason can be given that reflects "
            "how it decided."
        )
    else:
        main, *others = advice.reasons
        why = f"Why: mainly because {main.text}"
        for reason in others:
            why += f"; also because {reason.text}"
        lines.append(why + ".")
    lines.append(f"You currently hold {_holding_text(advice.holding)}.")
    lines.append("")
    record = advice.track_record
    if record is None:
        lines.append(
            "Track record: none yet; this is the first day of the record."
        )
    else:
        lines += [
            f"Track record from {_long_date(record.start)} ({record.days} "
            "days, after fees and slippage):",
            f"  Following this advisor: {record.advisor_return:+.1%}, "
            f"worst fall {record.advisor_max_drawdown:.1%}",
            f"  Buy-and-hold BTC:       {record.btc_return:+.1%}, "
            f"worst fall {record.btc_max_drawdown:.1%}",
        ]
    lines += ["", RISK_WARNING]
    return "\n".join(lines)


def _follow_policy(
    model: PPO, config: ExperimentConfig, data: TrainingData, steps: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Follow the deterministic policy for steps days of validation.

    Returns the observation at the close of decision day steps and the
    per-day returns, turnover, costs and risky weights of the days before
    it. The environment starts in cash on the first validation decision day,
    as the validation evaluation does, and is reset with the config's seed.
    """
    env = CryptoAllocEnv.from_config(
        config,
        data.validation_features,
        data.validation_market,
        episode_length=len(data.validation_features) - 1,
        random_start=False,
    )
    returns: list[float] = []
    turnover: list[float] = []
    costs: list[float] = []
    weights: list[np.ndarray] = []
    try:
        observation, _ = env.reset(seed=config.seed)
        for _ in range(steps):
            predicted, _ = model.predict(observation, deterministic=True)
            observation, _, _, _, info = env.step(
                np.int64(np.asarray(predicted).item())
            )
            returns.append(float(info["portfolio_return"]))  # type: ignore[arg-type]
            turnover.append(float(info["turnover"]))  # type: ignore[arg-type]
            costs.append(
                float(info["fee"]) + float(info["slippage"])  # type: ignore[arg-type]
            )
            weights.append(np.asarray(info["weights"], dtype=float))
    finally:
        env.close()
    return observation.copy(), {
        "returns": np.asarray(returns, dtype=float),
        "turnover": np.asarray(turnover, dtype=float),
        "costs": np.asarray(costs, dtype=float),
        "weights": np.asarray(weights, dtype=float).reshape(-1, 2),
    }


def _track_record(
    config: ExperimentConfig,
    data: TrainingData,
    steps: int,
    past: dict[str, np.ndarray],
) -> TrackRecord | None:
    """Score the days already followed against buy-and-hold BTC.

    Buy-and-hold BTC is decided on the same days, so both cover the same
    returns. Returns None when no day has been followed yet.
    """
    if steps == 0:
        return None
    dates = pd.DatetimeIndex(data.validation_features.index[: steps + 1])
    settings: ExecutionSettings = {
        "fee_rate": config.fee_rate,
        "slippage_model": config.slippage_model,
        "slippage_bps": config.slippage_bps,
        "slippage_window": config.slippage_window,
        "fill_delay": config.fill_delay,
    }
    btc = buy_and_hold_btc(data.validation_market, dates, **settings)
    advisor = calculate_metrics(
        past["returns"], past["turnover"], past["costs"], past["weights"]
    )
    benchmark = calculate_metrics(
        btc["portfolio_return"].to_numpy(dtype=float),
        btc["turnover"].to_numpy(dtype=float),
        btc["total_costs"].to_numpy(dtype=float),
        btc[["btc_weight", "eth_weight"]].to_numpy(dtype=float),
    )
    return TrackRecord(
        # dates[0] is the first decision (the last training close); its
        # fill, and the first return, fall on dates[1].
        start=dates[1],
        days=steps,
        advisor_return=_compound(past["returns"]),
        advisor_max_drawdown=advisor.max_drawdown,
        btc_return=_compound(btc["portfolio_return"].to_numpy(dtype=float)),
        btc_max_drawdown=benchmark.max_drawdown,
    )


def _compound(returns: np.ndarray) -> float:
    """Return prod(1 + r) - 1 of daily simple returns, as a fraction.

    eval.stats.cumulative_return computes the same but needs two days or
    more; a track record can be one day long.
    """
    return float(np.expm1(np.log1p(np.asarray(returns, dtype=float)).sum()))


def _describe(
    concept: str,
    observation: np.ndarray,
    groups: dict[str, tuple[int, ...]],
    holding: tuple[float, ...],
) -> str:
    """Describe a concept's value today in words, relative to training.

    A market concept belongs to one coin, so the text names exactly the
    features the occlusion reset; their scaled values are averaged, and
    zero is the training average.
    """
    if concept == HOLDING_CONCEPT:
        return f"you hold {_holding_text(holding)}"
    coin, theme = concept.split(" ", 1)
    noun, higher, lower = next(
        (words, up, down)
        for name, _, words, up, down in _MARKET_THEMES
        if name == theme
    )
    above = float(np.mean(observation[list(groups[concept])])) > 0
    comparison = higher if above else lower
    return f"{coin}'s {noun} is {comparison} than its training-period average"


def _holding_text(holding: tuple[float, ...]) -> str:
    """Describe [cash, BTC, ETH] weights, rounded to whole percent."""
    parts = [
        f"{weight:.0%} {name}"
        for name, weight in zip(("cash", *_COINS), holding, strict=True)
        if round(weight, 2) > 0
    ]
    return ", ".join(parts) if parts else "nothing"


def _long_date(timestamp: pd.Timestamp) -> str:
    """Format a day as, for example, 1 August 2019."""
    return f"{timestamp.day} {timestamp:%B %Y}"
