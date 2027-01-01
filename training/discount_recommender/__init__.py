"""Explainable, constraint-aware discount recommendation engine.

This package is rule-based decision logic. It is NOT a trained machine-learning
model. The engine takes an upstream surplus prediction (Task 002) and merchant
constraints, then returns a bounded discount suggestion with a readable
explanation.

Synthetic simulation only for evaluation. Results are a demonstration, not
real-world business validation.
"""

from training.discount_recommender.engine import (
    FLAT_BASELINE_PERCENT,
    recommend_discount,
    recommend_flat_30,
)
from training.discount_recommender.schema import (
    ConstraintStatus,
    FactorContribution,
    RecommendationInput,
    RecommendationOutput,
    parse_recommendation_input,
)

__all__ = [
    "FLAT_BASELINE_PERCENT",
    "ConstraintStatus",
    "FactorContribution",
    "RecommendationInput",
    "RecommendationOutput",
    "parse_recommendation_input",
    "recommend_discount",
    "recommend_flat_30",
]
