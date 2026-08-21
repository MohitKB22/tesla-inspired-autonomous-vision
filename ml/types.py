"""Core data structures shared by every perception stage.

These are plain dataclasses rather than Pydantic models so the ML layer stays
independent of the web framework. The API layer converts them to Pydantic
response schemas at the boundary.

Design rules encoded here:

* Uncertainty is always representable. Distances, TTC and lane geometry are
  ``None`` when unknown - never a fabricated number.
* Anything derived from an uncalibrated monocular camera carries an explicit
  ``metric`` flag and a ``quality`` score so consumers cannot mistake an
  estimate for a measurement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RiskLevel(str, Enum):
    """Collision-risk states. ``UNKNOWN`` is a first-class outcome."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    UNKNOWN = "UNKNOWN"


class EgoLane(str, Enum):
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"
    UNKNOWN = "unknown"


class TrafficLightState(str, Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    UNKNOWN = "unknown"


class InferenceMode(str, Enum):
    """Execution modes. ``DEMO`` results are always labelled as such."""

    REAL = "real"
    CLASSICAL = "classical"
    DEMO = "demo"


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in pixel coordinates (top-left origin)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        # Normalise inverted boxes instead of trusting caller ordering.
        if self.x2 < self.x1:
            object.__setattr__(self, "x1", self.x2)
            object.__setattr__(self, "x2", self.x1)
        if self.y2 < self.y1:
            object.__setattr__(self, "y1", self.y2)
            object.__setattr__(self, "y2", self.y1)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Ground-contact point - the reference used for distance estimation."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def clip(self, width: float, height: float) -> BBox:
        """Clamp the box to frame bounds."""
        return BBox(
            x1=min(max(self.x1, 0.0), width),
            y1=min(max(self.y1, 0.0), height),
            x2=min(max(self.x2, 0.0), width),
            y2=min(max(self.y2, 0.0), height),
        )

    def scale(self, sx: float, sy: float) -> BBox:
        return BBox(self.x1 * sx, self.y1 * sy, self.x2 * sx, self.y2 * sy)

    def iou(self, other: BBox) -> float:
        """Intersection over union with another box."""
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    def to_xywh(self) -> list[float]:
        return [self.x1, self.y1, self.width, self.height]

    @classmethod
    def from_list(cls, values: list[float] | tuple[float, ...]) -> BBox:
        if len(values) != 4:
            raise ValueError(f"bbox requires 4 values, got {len(values)}")
        return cls(float(values[0]), float(values[1]), float(values[2]), float(values[3]))

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float) -> BBox:
        return cls(x, y, x + w, y + h)


@dataclass
class Detection:
    """A single-frame object detection."""

    bbox: BBox
    confidence: float
    class_name: str
    class_id: int = -1
    frame_id: int = 0
    timestamp: float = 0.0
    #: Extra per-class attributes, e.g. traffic-light state or sign type.
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(v, 2) for v in self.bbox.to_list()],
            "confidence": round(float(self.confidence), 4),
            "class_name": self.class_name,
            "class_id": self.class_id,
            "frame_id": self.frame_id,
            "timestamp": round(float(self.timestamp), 4),
            "attributes": self.attributes,
        }


@dataclass
class LaneLine:
    """One fitted lane boundary.

    ``coefficients`` are for ``x = f(y)`` (a polynomial in image-row space),
    which stays well-conditioned for near-vertical lane markings.
    """

    side: str  # "left" | "right"
    points: list[tuple[float, float]]
    coefficients: list[float]
    confidence: float
    #: Number of raw support points the fit was derived from.
    support: int = 0

    def x_at(self, y: float) -> float:
        """Evaluate the fitted polynomial at image row ``y``."""
        if not self.coefficients:
            return float("nan")
        degree = len(self.coefficients) - 1
        return float(sum(c * (y ** (degree - i)) for i, c in enumerate(self.coefficients)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "points": [[round(x, 1), round(y, 1)] for x, y in self.points],
            "coefficients": [float(c) for c in self.coefficients],
            "confidence": round(float(self.confidence), 4),
            "support": self.support,
        }


@dataclass
class LaneResult:
    """Lane-detection output for one frame.

    When ``lane_confidence`` falls below the configured floor the detector must
    return an empty ``lanes`` list and ``ego_lane = UNKNOWN`` rather than
    fabricating geometry.
    """

    lanes: list[LaneLine] = field(default_factory=list)
    lane_confidence: float = 0.0
    ego_lane: EgoLane = EgoLane.UNKNOWN
    #: Horizontal image coordinate of the estimated lane centre, if derivable.
    lane_center_x: float | None = None
    #: Signed offset of the ego vehicle from lane centre, in image pixels.
    lane_offset_px: float | None = None
    degraded: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "lanes": [lane.to_dict() for lane in self.lanes],
            "lane_confidence": round(float(self.lane_confidence), 4),
            "ego_lane": self.ego_lane.value,
            "lane_center_x": None if self.lane_center_x is None else round(self.lane_center_x, 2),
            "lane_offset_px": None if self.lane_offset_px is None else round(self.lane_offset_px, 2),
            "degraded": self.degraded,
            "reason": self.reason,
        }


@dataclass
class SignDetection:
    """A traffic sign or traffic light with its recognised state."""

    bbox: BBox
    confidence: float
    #: e.g. "stop", "speed_limit", "warning", "traffic_light", "unknown"
    sign_type: str = "unknown"
    light_state: TrafficLightState = TrafficLightState.UNKNOWN
    #: Populated only when a dataset/classifier supports the value.
    value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(v, 2) for v in self.bbox.to_list()],
            "confidence": round(float(self.confidence), 4),
            "sign_type": self.sign_type,
            "light_state": self.light_state.value,
            "value": self.value,
        }


@dataclass
class DepthEstimate:
    """Monocular depth for one object.

    ``metric`` is ``False`` whenever the camera is uncalibrated. In that case
    ``distance_m`` is an *estimate* derived from class-height priors and must be
    presented to users as "Estimated distance", never as a measurement.
    """

    distance_m: float | None
    metric: bool = False
    quality: float = 0.0
    method: str = "unavailable"
    #: Raw (unsmoothed) value, useful for diagnostics.
    raw_distance_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance_m": None if self.distance_m is None else round(float(self.distance_m), 2),
            "metric": self.metric,
            "quality": round(float(self.quality), 4),
            "method": self.method,
        }


@dataclass
class Track:
    """A persistent object track."""

    track_id: int
    class_name: str
    bbox: BBox
    confidence: float
    age: int = 0            # frames since creation
    hits: int = 0           # successful associations
    time_since_update: int = 0
    last_seen: float = 0.0  # timestamp seconds
    frame_id: int = 0
    depth: DepthEstimate | None = None
    #: Image-space velocity in px/frame (vx, vy).
    velocity_px: tuple[float, float] = (0.0, 0.0)
    #: Longitudinal range rate in m/s. Negative = approaching. None if unknown.
    velocity_mps: float | None = None
    confirmed: bool = False
    #: Recent bottom-centre positions, newest last - used for trajectory overlay.
    trajectory: list[tuple[float, float]] = field(default_factory=list)

    @property
    def distance_m(self) -> float | None:
        return self.depth.distance_m if self.depth else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "bbox": [round(v, 2) for v in self.bbox.to_list()],
            "confidence": round(float(self.confidence), 4),
            "age": self.age,
            "hits": self.hits,
            "time_since_update": self.time_since_update,
            "last_seen": round(float(self.last_seen), 4),
            "frame_id": self.frame_id,
            "depth": self.depth.to_dict() if self.depth else None,
            "distance_m": None if self.distance_m is None else round(float(self.distance_m), 2),
            "velocity_px": [round(v, 2) for v in self.velocity_px],
            "velocity_mps": None if self.velocity_mps is None else round(float(self.velocity_mps), 3),
            "confirmed": self.confirmed,
            "trajectory": [[round(x, 1), round(y, 1)] for x, y in self.trajectory[-24:]],
        }


@dataclass
class RiskAssessment:
    """Explainable collision-risk output.

    ``reason`` is mandatory: the UI displays *why* a state was produced. A HIGH
    state requires temporal evidence, never proximity alone.
    """

    level: RiskLevel = RiskLevel.UNKNOWN
    score: float = 0.0
    ttc_seconds: float | None = None
    reason: str = "No assessment performed"
    quality: float = 0.0
    track_id: int | None = None
    class_name: str | None = None
    timestamp: float = 0.0
    #: Named contributions to ``score``, for transparency in the dashboard.
    factors: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "risk": self.level.value,  # spec-compatible alias
            "score": round(float(self.score), 4),
            "ttc_seconds": None if self.ttc_seconds is None else round(float(self.ttc_seconds), 2),
            "reason": self.reason,
            "quality": round(float(self.quality), 4),
            "track_id": self.track_id,
            "class_name": self.class_name,
            "timestamp": round(float(self.timestamp), 4),
            "factors": {k: round(float(v), 4) for k, v in self.factors.items()},
        }


@dataclass
class StageTiming:
    """Per-stage latency in milliseconds."""

    detection_ms: float = 0.0
    lanes_ms: float = 0.0
    signs_ms: float = 0.0
    depth_ms: float = 0.0
    tracking_ms: float = 0.0
    risk_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "detection_ms": round(self.detection_ms, 2),
            "lanes_ms": round(self.lanes_ms, 2),
            "signs_ms": round(self.signs_ms, 2),
            "depth_ms": round(self.depth_ms, 2),
            "tracking_ms": round(self.tracking_ms, 2),
            "risk_ms": round(self.risk_ms, 2),
            "total_ms": round(self.total_ms, 2),
        }


@dataclass
class FrameEvent:
    """The complete per-frame payload streamed over the WebSocket."""

    frame_id: int
    timestamp: float
    fps: float = 0.0
    latency_ms: float = 0.0
    width: int = 0
    height: int = 0
    objects: list[Detection] = field(default_factory=list)
    lanes: LaneResult = field(default_factory=LaneResult)
    signs: list[SignDetection] = field(default_factory=list)
    tracks: list[Track] = field(default_factory=list)
    risk: RiskAssessment = field(default_factory=RiskAssessment)
    risk_events: list[RiskAssessment] = field(default_factory=list)
    timings: StageTiming = field(default_factory=StageTiming)
    mode: InferenceMode = InferenceMode.CLASSICAL
    #: True only in demo mode. The dashboard renders a DEMO watermark on it.
    demo: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "timestamp": round(float(self.timestamp), 4),
            "fps": round(float(self.fps), 2),
            "latency_ms": round(float(self.latency_ms), 2),
            "width": self.width,
            "height": self.height,
            "objects": [o.to_dict() for o in self.objects],
            "lanes": self.lanes.to_dict(),
            "signs": [s.to_dict() for s in self.signs],
            "tracks": [t.to_dict() for t in self.tracks],
            "risk": self.risk.to_dict(),
            "risk_events": [r.to_dict() for r in self.risk_events],
            "timings": self.timings.to_dict(),
            "mode": self.mode.value,
            "demo": self.demo,
            "counts": {
                "objects": len(self.objects),
                "tracks": len([t for t in self.tracks if t.confirmed]),
                "signs": len(self.signs),
            },
        }


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division that returns ``default`` instead of raising or producing inf/NaN."""
    if denominator == 0 or not math.isfinite(denominator):
        return default
    result = numerator / denominator
    return result if math.isfinite(result) else default
