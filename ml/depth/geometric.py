"""Geometric monocular distance estimation.

Two complementary pinhole relations are used:

**Object-height relation** - for an object of true height ``H`` metres whose
image height is ``h`` pixels, with focal length ``f`` pixels::

    Z = f * H / h

**Ground-plane relation** - for a camera at height ``Hc`` above a flat road, an
object whose base projects ``dy`` pixels below the horizon is at::

    Z = f * Hc / dy

The two are averaged when both are usable, which is more stable than either
alone: the height relation degrades for truncated boxes, the ground-plane
relation degrades when the base is occluded or near the horizon.

**This is an estimate, not a measurement.** Both relations need a focal length.
When none is configured the module falls back to a focal length inferred from an
assumed field of view, sets ``metric=False``, and the UI labels the result
"Estimated distance". Every output carries a ``quality`` score reflecting box
size, truncation and horizon proximity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ml.base import DepthEstimator, ModelInfo
from ml.types import DepthEstimate, Detection

#: Real-world height priors in metres. Deliberately conservative averages -
#: individual vehicles vary by +/-30%, which is the dominant error source.
DEFAULT_CLASS_HEIGHTS_M: dict[str, float] = {
    "car": 1.50,
    "truck": 3.20,
    "bus": 3.20,
    "motorcycle": 1.60,
    "bicycle": 1.70,
    "pedestrian": 1.70,
    "traffic_light": 0.90,
    "traffic_sign": 0.75,
}


@dataclass
class DepthConfig:
    """Configuration for distance estimation."""

    enabled: bool = True
    #: Focal length in pixels. ``None`` = uncalibrated -> non-metric estimates.
    camera_focal_px: float | None = None
    #: Camera mounting height above the road, metres.
    camera_height_m: float = 1.5
    #: Assumed horizontal field of view, used only when focal length is unknown.
    assumed_hfov_deg: float = 60.0
    #: Fraction of frame height where the horizon sits (0 = top).
    horizon_ratio: float = 0.46
    #: EMA weight for the *previous* value; 0 disables smoothing.
    smoothing: float = 0.6
    max_distance_m: float = 120.0
    min_distance_m: float = 0.5
    class_heights_m: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_HEIGHTS_M)
    )

    def __post_init__(self) -> None:
        if self.camera_focal_px is not None and self.camera_focal_px <= 0:
            raise ValueError("camera_focal_px must be positive when provided")
        if self.camera_height_m <= 0:
            raise ValueError("camera_height_m must be positive")
        if not 0.0 <= self.smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1)")
        if not 0.0 < self.horizon_ratio < 1.0:
            raise ValueError("horizon_ratio must be in (0, 1)")

    @property
    def is_calibrated(self) -> bool:
        return self.camera_focal_px is not None

    def focal_for_width(self, image_width: int) -> float:
        """Return the configured focal length, or derive one from the assumed FOV.

        The derived value is a *guess* used to keep distance ordering sensible;
        callers must not treat results built on it as metric.
        """
        if self.camera_focal_px is not None:
            return float(self.camera_focal_px)
        half_fov = math.radians(self.assumed_hfov_deg / 2.0)
        return float(image_width / (2.0 * math.tan(half_fov)))


class GeometricDepthEstimator(DepthEstimator):
    """Distance estimation from bounding-box geometry and class-height priors."""

    def __init__(self, config: DepthConfig | None = None) -> None:
        self.config = config or DepthConfig()
        #: Per-key EMA state for temporal smoothing.
        self._smoothed: dict[str, float] = {}

    # ------------------------------------------------------------------ info

    @property
    def info(self) -> ModelInfo:
        limitations = [
            "Assumes a flat road and a level, forward-facing camera; pitch "
            "changes (braking, speed bumps, slopes) bias every estimate.",
            "Uses class-average object heights - a compact car and an SUV at the "
            "same distance produce estimates differing by roughly 30%.",
            "Error grows super-linearly with distance; beyond ~40 m treat the "
            "value as an ordering, not a number.",
            "Truncated or occluded boxes break the height relation.",
        ]
        if not self.config.is_calibrated:
            limitations.insert(
                0,
                "NO CAMERA CALIBRATION CONFIGURED - focal length is inferred from "
                "an assumed field of view. Output is relative, metric=false, and "
                "must be displayed as 'Estimated distance'.",
            )
        return ModelInfo(
            name="geometric-depth",
            stage="depth",
            backend="geometric",
            version="1.0.0",
            available=True,
            device="cpu",
            degraded_from=getattr(self, "_degraded_from", None),
            degraded_reason=getattr(self, "_degraded_reason", None),
            limitations=limitations,
        )

    def mark_degraded(self, requested: str, reason: str) -> None:
        self._degraded_from = requested
        self._degraded_reason = reason

    def reset(self) -> None:
        self._smoothed.clear()

    # ------------------------------------------------------------- estimation

    def estimate(self, frame: np.ndarray, detections: list[Detection]) -> list[DepthEstimate]:
        if not self.config.enabled or frame is None or frame.size == 0:
            return [DepthEstimate(None, method="disabled") for _ in detections]

        height, width = frame.shape[:2]
        focal = self.config.focal_for_width(width)
        horizon_y = height * self.config.horizon_ratio

        return [
            self.estimate_one(det, focal, horizon_y, width, height, key=str(index))
            for index, det in enumerate(detections)
        ]

    def estimate_one(
        self,
        detection: Detection,
        focal_px: float,
        horizon_y: float,
        image_width: int,
        image_height: int,
        key: str | None = None,
    ) -> DepthEstimate:
        """Estimate distance for a single detection."""
        cfg = self.config
        box = detection.bbox
        true_height = cfg.class_heights_m.get(detection.class_name)

        if true_height is None or box.height < 2.0:
            return DepthEstimate(None, metric=False, quality=0.0, method="insufficient-geometry")

        # --- Relation 1: object height ------------------------------------
        height_distance = focal_px * true_height / box.height

        # --- Relation 2: ground plane -------------------------------------
        ground_distance: float | None = None
        delta_y = box.y2 - horizon_y
        if delta_y > 2.0:
            ground_distance = focal_px * cfg.camera_height_m / delta_y

        # Infrastructure is mounted above the road, so the ground-plane
        # relation does not apply to it.
        if detection.class_name in ("traffic_light", "traffic_sign"):
            ground_distance = None

        # --- Fuse ----------------------------------------------------------
        truncated = (
            box.x1 <= 1.0 or box.y1 <= 1.0
            or box.x2 >= image_width - 1.0 or box.y2 >= image_height - 1.0
        )
        if ground_distance is not None and not truncated:
            # Weight the ground-plane relation higher for nearby objects, where
            # the base is well resolved and the height relation is noisiest.
            weight = float(np.clip(1.0 - height_distance / 60.0, 0.25, 0.75))
            raw = weight * ground_distance + (1.0 - weight) * height_distance
            method = "geometric-fused"
        else:
            raw = height_distance
            method = "geometric-height"

        if not math.isfinite(raw) or raw <= 0:
            return DepthEstimate(None, metric=False, quality=0.0, method="non-finite")

        raw = float(np.clip(raw, cfg.min_distance_m, cfg.max_distance_m))
        quality = self._quality(detection, horizon_y, image_height, truncated, raw)

        smoothed = raw
        if key is not None and cfg.smoothing > 0:
            previous = self._smoothed.get(key)
            if previous is not None:
                smoothed = cfg.smoothing * previous + (1.0 - cfg.smoothing) * raw
            self._smoothed[key] = smoothed

        return DepthEstimate(
            distance_m=float(smoothed),
            # Only ever metric when a real focal length was supplied.
            metric=cfg.is_calibrated,
            quality=quality,
            method=method if cfg.is_calibrated else f"{method}-uncalibrated",
            raw_distance_m=raw,
        )

    def _quality(
        self,
        detection: Detection,
        horizon_y: float,
        image_height: int,
        truncated: bool,
        distance: float,
    ) -> float:
        """Score how much to trust this estimate, in [0, 1]."""
        box = detection.bbox

        # Larger boxes give a more stable height measurement.
        size_quality = float(np.clip(box.height / (image_height * 0.25), 0.0, 1.0))

        # Objects near the horizon have unreliable ground-plane geometry.
        horizon_gap = max(0.0, box.y2 - horizon_y)
        horizon_quality = float(np.clip(horizon_gap / (image_height * 0.15), 0.0, 1.0))

        # Distance itself degrades confidence.
        distance_quality = float(np.clip(1.0 - distance / self.config.max_distance_m, 0.1, 1.0))

        quality = 0.45 * size_quality + 0.30 * horizon_quality + 0.25 * distance_quality
        if truncated:
            quality *= 0.6
        if not self.config.is_calibrated:
            # Cap uncalibrated results: they can never be high-quality.
            quality = min(quality, 0.6)

        return float(np.clip(quality * detection.confidence, 0.0, 1.0))


class NullDepthEstimator(DepthEstimator):
    """Explicitly reports distance as unavailable.

    Used when depth is disabled. Returns ``None`` distances rather than zeros so
    downstream code and the UI display "unavailable" instead of "0 m".
    """

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name="null-depth",
            stage="depth",
            backend="none",
            version="1.0.0",
            available=True,
            device="cpu",
            limitations=["Depth estimation is disabled; all distances report as unavailable."],
        )

    def estimate(self, frame: np.ndarray, detections: list[Detection]) -> list[DepthEstimate]:
        return [
            DepthEstimate(None, metric=False, quality=0.0, method="disabled") for _ in detections
        ]
