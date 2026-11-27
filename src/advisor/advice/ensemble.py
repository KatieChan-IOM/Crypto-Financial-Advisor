"""One policy from several seeds: the "PPO" that H1 and H1b test.

Ten or more seeds are trained per configuration, but H1 compares one return
series with each baseline, so the seeds must be combined by a rule fixed
before the sealed run. The rule (Preliminary Report, Section 3.4) is the
probability-averaged ensemble: each day the seeds' action probabilities are
averaged and the most likely action is taken. It is a single policy a user
could follow, unlike the median seed (which changes from day to day) or an
average of the seeds' returns (which no user could earn without running
ten advisors). Seed spread is still reported separately, as a median and
interval over the individual seeds.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from stable_baselines3 import PPO

from advisor.advice.advisor import policy_probabilities


class SeedEnsemble:
    """Average the action probabilities of several policies, then argmax.

    It fits advisor.eval.rollout.ActionPolicy, so rollouts, baselines and
    the advisor can use it in place of one Stable-Baselines3 model. Ties
    go to the lowest action index (cash first), as np.argmax breaks them.

    Attributes:
        models: The member policies, in the order given.
        num_timesteps: The smallest training-step count among the members.
    """

    def __init__(self, models: Sequence[PPO]) -> None:
        """Wrap at least two trained policies.

        Raises:
            ValueError: For fewer than two members.
        """
        if len(models) < 2:
            raise ValueError("an ensemble needs at least two policies")
        self.models = tuple(models)
        self.num_timesteps = min(model.num_timesteps for model in self.models)

    def probabilities(self, observations: np.ndarray) -> np.ndarray:
        """Return the members' mean action probabilities, one row each."""
        return np.mean(
            [
                policy_probabilities(model, observations)
                for model in self.models
            ],
            axis=0,
        )

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        """Return the most likely action under the averaged probabilities.

        Raises:
            ValueError: If deterministic is False; the ensemble has no
                sampling mode, and evaluation never samples.
        """
        if not deterministic:
            raise ValueError("the seed ensemble is deterministic only")
        mean = self.probabilities(observation)
        return np.asarray(int(np.argmax(mean[0]))), None
