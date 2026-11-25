"""Strategy evaluation: shared metrics and policy rollouts."""

from advisor.eval.metrics import PerformanceMetrics, calculate_metrics
from advisor.eval.rollout import (
    ActionPolicy,
    PolicyRollout,
    action_shares,
    evaluate_policy,
    rollout_metrics,
    rollout_policy,
)

__all__ = [
    "ActionPolicy",
    "PerformanceMetrics",
    "PolicyRollout",
    "action_shares",
    "calculate_metrics",
    "evaluate_policy",
    "rollout_metrics",
    "rollout_policy",
]
