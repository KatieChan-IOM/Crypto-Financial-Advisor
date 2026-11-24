"""Optional scratch PPO implementation used only for SB3 cross-checks."""

from advisor.crosscheck.ppo import (
    PPOAgent,
    Rollout,
    clipped_policy_loss,
    compute_gae,
)

__all__ = ["PPOAgent", "Rollout", "clipped_policy_loss", "compute_gae"]
