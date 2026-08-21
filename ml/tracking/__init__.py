"""Multi-object tracking stage.

Provides persistent track IDs, occlusion handling and motion estimates. The
tracker is pure NumPy and identical across all three inference modes - tracking
quality depends on detection quality, not on which detector produced it.
"""

from __future__ import annotations

from ml.base import ObjectTracker
from ml.tracking.bytetrack import ByteTracker, TrackerConfig, greedy_match
from ml.tracking.kalman import KalmanBoxFilter, bbox_to_state, state_to_bbox
from ml.types import InferenceMode

__all__ = [
    "ByteTracker",
    "KalmanBoxFilter",
    "ObjectTracker",
    "TrackerConfig",
    "bbox_to_state",
    "build_tracker",
    "greedy_match",
    "state_to_bbox",
]


def build_tracker(
    mode: InferenceMode | str = InferenceMode.CLASSICAL,
    config: TrackerConfig | None = None,
    **_: object,
) -> ByteTracker:
    """Construct the tracker. Identical for every inference mode."""
    return ByteTracker(config)
