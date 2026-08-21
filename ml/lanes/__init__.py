"""Lane detection stage.

The default backend is classical (OpenCV) and needs no weights. A learned lane
model (UFLD, CLRNet, ...) can be dropped in later by implementing
:class:`ml.base.LaneDetector` and registering it in :func:`build_lane_detector` -
nothing downstream needs to change.

Note on ``ego_lane``: it reports the ego vehicle's *position within its own lane*
(left of centre / centred / right of centre), not which numbered lane of the
carriageway the vehicle occupies. A single forward monocular camera cannot
reliably determine the latter, so the platform does not claim to.
"""

from __future__ import annotations

import logging

from ml.base import LaneDetector
from ml.lanes.detector import ClassicalLaneDetector, LaneConfig
from ml.lanes.fitting import (
    PolyFit,
    fit_confidence,
    fit_lane_polynomial,
    is_plausible_lane_pair,
    lane_separation,
    sample_curve,
    smooth_coefficients,
)
from ml.types import InferenceMode

logger = logging.getLogger(__name__)

__all__ = [
    "ClassicalLaneDetector",
    "LaneConfig",
    "LaneDetector",
    "PolyFit",
    "build_lane_detector",
    "fit_confidence",
    "fit_lane_polynomial",
    "is_plausible_lane_pair",
    "lane_separation",
    "sample_curve",
    "smooth_coefficients",
]


def build_lane_detector(
    mode: InferenceMode | str = InferenceMode.CLASSICAL,
    config: LaneConfig | None = None,
    **_: object,
) -> LaneDetector:
    """Construct the lane detector for an execution mode.

    All three modes currently resolve to :class:`ClassicalLaneDetector`: no
    learned lane model ships with the platform, and substituting a fabricated
    one in ``real`` mode would misrepresent accuracy. The interface is in place
    so a real model can be added without touching the pipeline.
    """
    mode = InferenceMode(mode) if isinstance(mode, str) else mode
    if mode is InferenceMode.REAL:
        logger.info(
            "no learned lane model is bundled; using the classical lane backend "
            "(see docs/model-selection.md)"
        )
    return ClassicalLaneDetector(config)
