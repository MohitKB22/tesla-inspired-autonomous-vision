"""Detection configuration and shared post-processing."""

from __future__ import annotations

from dataclasses import dataclass

from ml import SUPPORTED_CLASSES
from ml.base import Detector
from ml.detection.nms import class_aware_nms, clip_detections, merge_duplicates
from ml.types import Detection


@dataclass
class DetectionConfig:
    """Runtime knobs for any detector backend."""

    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    max_detections: int = 100
    #: Empty tuple means "all supported classes".
    class_filter: tuple[str, ...] = ()
    input_width: int = 640
    input_height: int = 384
    device: str = "cpu"
    weights_path: str | None = None
    classes: tuple[str, ...] = SUPPORTED_CLASSES
    #: Drop boxes nested inside a higher-scoring box of the same class.
    merge_contained: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.conf_threshold <= 1.0:
            raise ValueError(f"conf_threshold must be in [0, 1], got {self.conf_threshold}")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in [0, 1], got {self.iou_threshold}")
        if self.max_detections < 1:
            raise ValueError(f"max_detections must be >= 1, got {self.max_detections}")
        if self.input_width < 32 or self.input_height < 32:
            raise ValueError("input dimensions must be at least 32px")
        unknown = set(self.class_filter) - set(self.classes)
        if unknown:
            raise ValueError(f"unknown classes in class_filter: {sorted(unknown)}")

    @property
    def active_classes(self) -> tuple[str, ...]:
        return self.class_filter if self.class_filter else self.classes

    def accepts(self, class_name: str) -> bool:
        return class_name in self.active_classes


class BaseDetector(Detector):
    """Base providing the post-processing every backend shares.

    Backends implement raw inference and call :meth:`postprocess`, which applies
    the confidence gate, class allowlist, frame clipping, NMS, duplicate merging
    and the detection cap - in that order - so behaviour is identical across
    backends and testable in isolation.
    """

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()

    @property
    def degradation(self) -> tuple[str | None, str | None]:
        """``(degraded_from, reason)`` when this backend was a substitution."""
        return (
            getattr(self, "_degraded_from", None),
            getattr(self, "_degraded_reason", None),
        )

    def mark_degraded(self, requested: str, reason: str) -> None:
        self._degraded_from = requested
        self._degraded_reason = reason

    def postprocess(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
        frame_id: int = 0,
        timestamp: float = 0.0,
    ) -> list[Detection]:
        cfg = self.config

        filtered = [
            d for d in detections
            if d.confidence >= cfg.conf_threshold and cfg.accepts(d.class_name)
        ]
        filtered = clip_detections(filtered, frame_width, frame_height)
        filtered = class_aware_nms(filtered, cfg.iou_threshold, cfg.max_detections)
        if cfg.merge_contained:
            filtered = merge_duplicates(filtered)

        for det in filtered:
            det.frame_id = frame_id
            det.timestamp = timestamp
            if det.class_id < 0 and det.class_name in cfg.classes:
                det.class_id = cfg.classes.index(det.class_name)

        return filtered[: cfg.max_detections]
