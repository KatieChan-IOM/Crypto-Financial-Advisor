"""The reference strategies and cost scenarios scored beside the policy.

Everything here runs on the policy's own validation days, through the shared
execution engine, so the policy, the baselines and every cost scenario cover
the same returns.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from advisor.baselines import (
    ExecutionSettings,
    buy_and_hold_btc,
    buy_and_hold_eth,
    hold_cash,
    monthly_equal_weight,
)
from advisor.config import ExperimentConfig
from advisor.env import CryptoAllocEnv
from advisor.eval import (
    ActionPolicy,
    PerformanceMetrics,
    calculate_metrics,
    rollout_metrics,
    rollout_policy,
)
from advisor.training.fold import TrainingData
from advisor.training.summary import ScenarioResult


def baseline_frames(
    config: ExperimentConfig, data: TrainingData
) -> dict[str, pd.DataFrame]:
    """Return the references' daily results on the policy's validation dates.

    The frames are buy_and_hold_btc, equal_weight_btc_eth (monthly
    rebalanced), buy_and_hold_eth and cash, traded with the config's fee,
    slippage model and fill delay and decided on the same days as the policy,
    so the comparison covers the same returns. The last two are references
    rather than competitors: the coin the policy did not hold, and doing
    nothing.
    """
    dates = pd.DatetimeIndex(data.validation_features.index)
    settings: ExecutionSettings = {
        "fee_rate": config.fee_rate,
        "slippage_model": config.slippage_model,
        "slippage_bps": config.slippage_bps,
        "slippage_window": config.slippage_window,
        "fill_delay": config.fill_delay,
    }
    return {
        "buy_and_hold_btc": buy_and_hold_btc(
            data.validation_market, dates, **settings
        ),
        "equal_weight_btc_eth": monthly_equal_weight(
            data.validation_market, dates, **settings
        ),
        "buy_and_hold_eth": buy_and_hold_eth(
            data.validation_market, dates, **settings
        ),
        "cash": hold_cash(data.validation_market, dates, **settings),
    }


def evaluate_baselines(
    config: ExperimentConfig, data: TrainingData
) -> dict[str, PerformanceMetrics]:
    """Evaluate baselines on the policy's exact validation dates.

    Returns metrics for every reference in baseline_frames, so the
    comparison covers the same returns.
    """
    return {
        name: calculate_metrics(
            frame["portfolio_return"].to_numpy(dtype=float),
            frame["turnover"].to_numpy(dtype=float),
            frame["total_costs"].to_numpy(dtype=float),
            frame[["btc_weight", "eth_weight"]].to_numpy(dtype=float),
        )
        for name, frame in baseline_frames(config, data).items()
    }


def cost_scenarios(config: ExperimentConfig) -> dict[str, ExperimentConfig]:
    """Return the config under each slippage scenario every run reports.

    The scenarios differ only in slippage (the fee, fill delay and everything
    else are the config's), so the same policy and references can be scored
    under each:

    * fee_only: no slippage, the optimistic reference.
    * fixed_bps: a constant half-spread of config.slippage_bps.
    * fixed_bps_doubled: twice that, the Evaluation Plan's slippage stress.
    * corwin_schultz: the smoothed daily high-low estimate, over the config's
      slippage_window. It overstates the measured half-spread on this data by
      more than an order of magnitude (see the slippage calibration), so it
      is a stress case.
    * corwin_schultz_daily: that estimate with each day floored at zero
      before averaging (window 1), the harshest case.
    """
    return {
        "fee_only": replace(config, slippage_model="none"),
        "fixed_bps": replace(config, slippage_model="fixed_bps"),
        "fixed_bps_doubled": replace(
            config,
            slippage_model="fixed_bps",
            slippage_bps=2 * config.slippage_bps,
        ),
        "corwin_schultz": replace(config, slippage_model="corwin_schultz"),
        "corwin_schultz_daily": replace(
            config, slippage_model="corwin_schultz", slippage_window=1
        ),
    }


def evaluate_cost_scenarios(
    model: ActionPolicy, config: ExperimentConfig, data: TrainingData
) -> dict[str, ScenarioResult]:
    """Score the trained policy and the references under every cost scenario.

    The policy is not retrained: its deterministic actions are replayed on
    validation under each scenario's costs, which shows how much of its result
    depends on the slippage assumption. The references are re-run under the
    same costs.
    """
    results = {}
    for name, variant in cost_scenarios(config).items():
        env = CryptoAllocEnv.from_config(
            variant,
            data.validation_features,
            data.validation_market,
            episode_length=len(data.validation_features) - 1,
            random_start=False,
        )
        try:
            policy = rollout_metrics(rollout_policy(model, env))
        finally:
            env.close()
        results[name] = ScenarioResult(
            policy=policy, baselines=evaluate_baselines(variant, data)
        )
    return results
