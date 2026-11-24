"""Optional scratch PPO implementation used only for SB3 cross-checks.

``scripts/ppo_crosscheck.py`` trains it beside SB3 on synthetic markets. It is
not used for any reported result.
"""

from advisor.crosscheck.ppo import (
    PPOAgent,
    Rollout,
    clipped_policy_loss,
    compute_gae,
)

__all__ = ["PPOAgent", "Rollout", "clipped_policy_loss", "compute_gae"]
