"""Collision-risk estimation stage.

Deliberately a heuristic rather than a learned model: the platform's value here
is an *explainable* risk state, and every assessment ships with the reason and
the score breakdown that produced it. See :mod:`ml.risk.estimator` for the gating
rules and ``docs/safety-and-limitations.md`` for what this does and does not
claim.
"""

from __future__ import annotations

from ml.base import RiskEstimator
from ml.risk.estimator import (
    INFRASTRUCTURE_CLASSES,
    HeuristicRiskEstimator,
    RiskConfig,
    summarise_ego_state,
)
from ml.types import InferenceMode, RiskLevel

__all__ = [
    "INFRASTRUCTURE_CLASSES",
    "HeuristicRiskEstimator",
    "RiskConfig",
    "RiskEstimator",
    "RiskLevel",
    "build_risk_estimator",
    "summarise_ego_state",
]


def build_risk_estimator(
    mode: InferenceMode | str = InferenceMode.CLASSICAL,
    config: RiskConfig | None = None,
    **_: object,
) -> RiskEstimator:
    """Construct the risk estimator. Identical for every inference mode."""
    return HeuristicRiskEstimator(config)
