"""Object detection stage.

Backends
--------
``yolo``       Ultralytics YOLO - best accuracy, needs the ``ml`` extras + weights.
``classical``  OpenCV motion/HOG/colour - always available, low accuracy.
``demo``       Deterministic synthetic scene - for UI and tests only.

Use :func:`build_detector` rather than instantiating a backend directly: it
implements the platform's fallback policy in one place.
"""

from __future__ import annotations

import logging

from ml.base import ModelUnavailableError
from ml.detection.base import BaseDetector, DetectionConfig
from ml.detection.classical import ClassicalDetector
from ml.detection.demo import DemoDetector
from ml.detection.nms import (
    class_aware_nms,
    clip_detections,
    iou_matrix,
    letterbox,
    merge_duplicates,
    nms,
    scale_detections,
    unletterbox_bbox,
)
from ml.detection.yolo import COCO_TO_PLATFORM, YoloDetector
from ml.types import InferenceMode

logger = logging.getLogger(__name__)

__all__ = [
    "COCO_TO_PLATFORM",
    "BaseDetector",
    "ClassicalDetector",
    "DemoDetector",
    "DetectionConfig",
    "YoloDetector",
    "build_detector",
    "class_aware_nms",
    "clip_detections",
    "iou_matrix",
    "letterbox",
    "merge_duplicates",
    "nms",
    "scale_detections",
    "unletterbox_bbox",
]


def build_detector(
    mode: InferenceMode | str = InferenceMode.CLASSICAL,
    config: DetectionConfig | None = None,
    *,
    strict: bool = False,
    device: str = "cpu",
) -> BaseDetector:
    """Construct the detector for an execution mode.

    Fallback policy:

    * ``demo`` -> :class:`DemoDetector`, always available.
    * ``classical`` -> :class:`ClassicalDetector`, always available.
    * ``real`` -> :class:`YoloDetector`. If the extras or weights are missing:
      raise :class:`ModelUnavailableError` when ``strict`` is set, otherwise log
      a warning and degrade to ``classical``. The active backend is always
      reported through ``GET /api/models``, so a degraded run is never silent.
    """
    mode = InferenceMode(mode) if isinstance(mode, str) else mode
    config = config or DetectionConfig()

    if mode is InferenceMode.DEMO:
        return DemoDetector(config)

    if mode is InferenceMode.CLASSICAL:
        return ClassicalDetector(config)

    detector = YoloDetector(config, weights_path=config.weights_path, device=device, lazy=True)
    try:
        detector.load()  # validate eagerly so failures surface at startup
        return detector
    except ModelUnavailableError as exc:
        if strict:
            raise
        logger.warning("real detection backend unavailable, degrading to classical: %s", exc)
        fallback = ClassicalDetector(config)
        fallback.mark_degraded("real", str(exc))
        return fallback
