"""The advisor: one day's recommendation, its reasons and its track record.

recommend turns a trained policy and a fold's validation data into an
:class:`Advice` for one decision day, and format_advice renders it as the
plain-English text a user reads. group_shapley_values gives the exact
grouped Shapley values of the same concepts, and SeedEnsemble combines the
seeds into the one policy the hypotheses test. Nothing here trains,
selects or scores a policy; the advisor only reports what a saved policy
does.
"""

from advisor.advice.advisor import (
    ACTION_LABELS,
    CLOSE_CALL_GAP,
    CONCEPTS,
    RISK_WARNING,
    Advice,
    Reason,
    TrackRecord,
    advice_dates,
    check_advice_date,
    concept_baseline,
    concept_groups,
    format_advice,
    occlusion_importance,
    policy_probabilities,
    recommend,
)
from advisor.advice.ensemble import SeedEnsemble
from advisor.advice.shapley import group_shapley_values

__all__ = [
    "ACTION_LABELS",
    "CLOSE_CALL_GAP",
    "CONCEPTS",
    "RISK_WARNING",
    "Advice",
    "Reason",
    "SeedEnsemble",
    "TrackRecord",
    "advice_dates",
    "check_advice_date",
    "concept_baseline",
    "concept_groups",
    "format_advice",
    "group_shapley_values",
    "occlusion_importance",
    "policy_probabilities",
    "recommend",
]
