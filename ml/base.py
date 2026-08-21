"""Abstract interfaces for every perception stage.

Each stage is defined once here and implemented by two or more backends. This is
what makes the platform's central rule enforceable: *if a feature cannot be
implemented robustly with available public data/models, provide a modular
interface with a reliable fallback and document the limitation* - rather than
faking accuracy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ml.types import (
    DepthEstimate,
    Detection,
    LaneResult,
    RiskAssessment,
    SignDetection,
    Track,
)


@dataclass
class ModelInfo:
    """Descriptive metadata surfaced by ``GET /api/models``."""

    name: str
    stage: str                  # detection | lanes | traffic_signs | depth | tracking | risk
    backend: str                # ultralytics | classical | demo | midas | bytetrack | heuristic
    version: str = "1.0.0"
    available: bool = True
    device: str = "cpu"
    weights_path: str | None = None
    checksum: str | None = None
    #: Human-readable remediation when ``available`` is False.
    error: str | None = None
    warmed_up: bool = False
    #: Honest statement of what this backend can and cannot do.
    limitations: list[str] = field(default_factory=list)
    #: Set when this backend was substituted for a requested one.
    degraded_from: str | None = None
    degraded_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stage": self.stage,
            "backend": self.backend,
            "version": self.version,
            "available": self.available,
            "status": "ready" if self.available else "unavailable",
            "device": self.device,
            "weights_path": self.weights_path,
            "checksum": self.checksum,
            "error": self.error,
            "warmed_up": self.warmed_up,
            "limitations": self.limitations,
            "degraded_from": self.degraded_from,
            "degraded_reason": self.degraded_reason,
        }


class Stage(ABC):
    """Common lifecycle for all perception components."""

    stage_name: str = "stage"

    @property
    @abstractmethod
    def info(self) -> ModelInfo:
        """Metadata about this backend, including availability and limitations."""

    def warmup(self) -> None:
        """Run a throwaway inference so the first real frame isn't an outlier."""
        return None

    def close(self) -> None:
        """Release any held resources (GPU memory, file handles, capture devices)."""
        return None


class Detector(Stage):
    """Object detector producing per-frame :class:`Detection` objects."""

    stage_name = "detection"

    @abstractmethod
    def detect(
        self, frame: np.ndarray, frame_id: int = 0, timestamp: float = 0.0
    ) -> list[Detection]:
        """Detect objects in a BGR frame.

        Implementations must honour the configured thresholds, apply NMS and the
        class allowlist, return boxes in the input frame's coordinate space, and
        never invent detections when the model is unavailable.
        """

    def reset(self) -> None:
        """Clear any temporal state (called when a new job starts)."""
        return None


class LaneDetector(Stage):
    """Lane boundary detector."""

    stage_name = "lanes"

    @abstractmethod
    def detect(self, frame: np.ndarray) -> LaneResult:
        """Estimate lane geometry.

        Must return a degraded :class:`LaneResult` (empty lanes, ``ego_lane``
        unknown) rather than a guess when confidence is below the floor.
        """

    def reset(self) -> None:
        return None


class SignRecognizer(Stage):
    """Traffic sign and traffic light recognition."""

    stage_name = "traffic_signs"

    @abstractmethod
    def recognize(
        self, frame: np.ndarray, detections: list[Detection] | None = None
    ) -> list[SignDetection]:
        """Classify sign/light regions.

        When the state cannot be determined the implementation must emit
        ``TrafficLightState.UNKNOWN`` instead of guessing.
        """


class DepthEstimator(Stage):
    """Monocular depth / distance estimation."""

    stage_name = "depth"

    @abstractmethod
    def estimate(self, frame: np.ndarray, detections: list[Detection]) -> list[DepthEstimate]:
        """Return one estimate per detection, aligned by index.

        Implementations must set ``metric=False`` unless a real camera
        calibration is configured, and must populate ``quality``.
        """

    def reset(self) -> None:
        return None


class ObjectTracker(Stage):
    """Multi-object tracker assigning persistent IDs."""

    stage_name = "tracking"

    @abstractmethod
    def update(
        self,
        detections: list[Detection],
        frame_id: int = 0,
        timestamp: float = 0.0,
        dt: float | None = None,
    ) -> list[Track]:
        """Associate detections with existing tracks and return active tracks."""

    @abstractmethod
    def reset(self) -> None:
        """Drop all tracks and reset ID allocation."""


class RiskEstimator(Stage):
    """Collision-risk heuristic.

    Explicitly *not* a safety-certified model. Implementations must produce a
    human-readable ``reason`` for every assessment.
    """

    stage_name = "risk"

    @abstractmethod
    def assess(
        self,
        tracks: list[Track],
        lanes: LaneResult,
        frame_shape: tuple[int, int],
        timestamp: float = 0.0,
    ) -> tuple[RiskAssessment, list[RiskAssessment]]:
        """Return ``(overall_assessment, per_track_assessments)``."""

    def reset(self) -> None:
        return None


class ModelUnavailableError(RuntimeError):
    """Raised when a required backend cannot be initialised.

    The message must tell the operator exactly how to fix it - the platform
    never silently pretends inference succeeded.
    """

    def __init__(self, stage: str, detail: str, remediation: str = "") -> None:
        self.stage = stage
        self.detail = detail
        self.remediation = remediation
        message = f"[{stage}] {detail}"
        if remediation:
            message += f" -> {remediation}"
        super().__init__(message)
