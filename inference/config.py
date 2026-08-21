"""Pipeline configuration assembly.

One place that turns flat settings (environment variables, YAML profiles) into
the typed per-stage config objects the ML layer expects. Keeping this separate
from the ML modules means ``ml`` never imports the web framework or reads the
environment - it only receives explicit values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ml.depth.geometric import DEFAULT_CLASS_HEIGHTS_M, DepthConfig
from ml.detection.base import DetectionConfig
from ml.lanes.detector import LaneConfig
from ml.risk.estimator import RiskConfig
from ml.tracking.bytetrack import TrackerConfig
from ml.traffic_signs.recognizer import SignConfig
from ml.types import InferenceMode


@dataclass
class PipelineConfig:
    """Complete configuration for one :class:`~inference.pipeline.PerceptionPipeline`."""

    mode: InferenceMode = InferenceMode.CLASSICAL
    device: str = "cpu"
    strict_models: bool = False

    input_width: int = 640
    input_height: int = 384
    #: Process every ``frame_skip + 1``-th frame.
    frame_skip: int = 0

    detection: DetectionConfig = field(default_factory=DetectionConfig)
    lanes: LaneConfig = field(default_factory=LaneConfig)
    signs: SignConfig = field(default_factory=SignConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    tracking: TrackerConfig = field(default_factory=TrackerConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)

    depth_backend: str = "auto"
    detector_weights: str | None = None
    depth_weights: str | None = None

    #: Enable/disable whole stages.
    enable_lanes: bool = True
    enable_signs: bool = True
    enable_depth: bool = True
    enable_tracking: bool = True
    enable_risk: bool = True

    def __post_init__(self) -> None:
        if self.frame_skip < 0:
            raise ValueError("frame_skip must be >= 0")
        if self.input_width < 32 or self.input_height < 32:
            raise ValueError("input dimensions must be at least 32px")

    @property
    def is_demo(self) -> bool:
        return self.mode is InferenceMode.DEMO

    def summary(self) -> dict[str, Any]:
        """Compact description for logs and ``GET /api/config``."""
        return {
            "mode": self.mode.value,
            "device": self.device,
            "strict_models": self.strict_models,
            "input_size": [self.input_width, self.input_height],
            "frame_skip": self.frame_skip,
            "depth_backend": self.depth_backend,
            "stages": {
                "detection": True,
                "lanes": self.enable_lanes,
                "traffic_signs": self.enable_signs,
                "depth": self.enable_depth,
                "tracking": self.enable_tracking,
                "risk": self.enable_risk,
            },
            "detection": {
                "conf_threshold": self.detection.conf_threshold,
                "iou_threshold": self.detection.iou_threshold,
                "max_detections": self.detection.max_detections,
                "class_filter": list(self.detection.class_filter),
            },
            "depth": {
                "calibrated": self.depth.is_calibrated,
                "camera_focal_px": self.depth.camera_focal_px,
                "camera_height_m": self.depth.camera_height_m,
            },
            "risk": {
                "ttc_high_seconds": self.risk.ttc_high_seconds,
                "ttc_medium_seconds": self.risk.ttc_medium_seconds,
                "min_track_age_frames": self.risk.min_track_age_frames,
            },
        }


def _as_tuple(value: Any) -> tuple[str, ...]:
    """Coerce a comma-separated string or sequence into a tuple of names."""
    if not value:
        return ()
    if isinstance(value, str):
        return tuple(v.strip() for v in value.split(",") if v.strip())
    return tuple(str(v).strip() for v in value if str(v).strip())


def build_pipeline_config(raw: dict[str, Any]) -> PipelineConfig:
    """Assemble a :class:`PipelineConfig` from a merged settings mapping.

    ``raw`` uses the same nested shape as ``configs/default.yaml``. Unknown keys
    are ignored so a newer config file does not break an older binary; missing
    keys fall back to the dataclass defaults.
    """
    inference = raw.get("inference", {}) or {}
    detection = raw.get("detection", {}) or {}
    lanes = raw.get("lanes", {}) or {}
    signs = raw.get("traffic_signs", {}) or {}
    depth = raw.get("depth", {}) or {}
    tracking = raw.get("tracking", {}) or {}
    risk = raw.get("risk", {}) or {}

    mode = InferenceMode(str(inference.get("mode", "classical")).lower())
    device = str(inference.get("device", "cpu"))
    input_width = int(inference.get("input_width", 640))
    input_height = int(inference.get("input_height", 384))

    model_dir = Path(str(raw.get("model_dir", "./models")))
    detector_weights = detection.get("weights") or raw.get("detector_weights")
    depth_weights = depth.get("weights") or raw.get("depth_weights")
    detector_path = str(model_dir / detector_weights) if detector_weights else None
    depth_path = str(model_dir / depth_weights) if depth_weights else None

    detection_config = DetectionConfig(
        conf_threshold=float(detection.get("conf_threshold", 0.35)),
        iou_threshold=float(detection.get("iou_threshold", 0.45)),
        max_detections=int(detection.get("max_detections", 100)),
        class_filter=_as_tuple(detection.get("class_filter")),
        input_width=input_width,
        input_height=input_height,
        device=device,
        weights_path=detector_path,
    )

    lane_config = LaneConfig(
        enabled=bool(lanes.get("enabled", True)),
        roi_top_ratio=float(lanes.get("roi_top_ratio", 0.55)),
        canny_low=int(lanes.get("canny_low", 60)),
        canny_high=int(lanes.get("canny_high", 160)),
        poly_degree=int(lanes.get("poly_degree", 2)),
        min_points_for_fit=int(lanes.get("min_points_for_fit", 12)),
        min_confidence=float(lanes.get("min_confidence", 0.25)),
        smoothing=float(lanes.get("smoothing", 0.5)),
    )

    sign_config = SignConfig(
        enabled=bool(signs.get("enabled", True)),
        min_area_px=int(signs.get("min_area_px", 120)),
        max_area_ratio=float(signs.get("max_area_ratio", 0.05)),
        light_min_saturation=int(signs.get("light_min_saturation", 90)),
        light_min_value=int(signs.get("light_min_value", 90)),
        unknown_when_ambiguous=bool(signs.get("unknown_when_ambiguous", True)),
        classifier_weights=(
            str(model_dir / signs["weights"]) if signs.get("weights") else None
        ),
    )

    focal = depth.get("camera_focal_px")
    depth_config = DepthConfig(
        enabled=bool(depth.get("enabled", True)),
        camera_focal_px=float(focal) if focal not in (None, "", "null") else None,
        camera_height_m=float(depth.get("camera_height_m", 1.5)),
        smoothing=float(depth.get("smoothing", 0.6)),
        max_distance_m=float(depth.get("max_distance_m", 120.0)),
        class_heights_m=dict(depth.get("class_heights_m") or DEFAULT_CLASS_HEIGHTS_M),
    )

    tracker_config = TrackerConfig(
        high_score_threshold=float(tracking.get("high_score_threshold", 0.5)),
        low_score_threshold=float(tracking.get("low_score_threshold", 0.15)),
        match_iou_threshold=float(tracking.get("match_iou_threshold", 0.25)),
        max_age_frames=int(tracking.get("max_age_frames", 30)),
        min_hits=int(tracking.get("min_hits", 3)),
        max_tracks=int(tracking.get("max_tracks", 200)),
    )

    risk_config = RiskConfig(
        enabled=bool(risk.get("enabled", True)),
        ttc_high_seconds=float(risk.get("ttc_high_seconds", 1.8)),
        ttc_medium_seconds=float(risk.get("ttc_medium_seconds", 3.5)),
        min_track_age_frames=int(risk.get("min_track_age_frames", 3)),
        ego_path_width_m=float(risk.get("ego_path_width_m", 2.2)),
        distance_high_m=float(risk.get("distance_high_m", 8.0)),
        distance_medium_m=float(risk.get("distance_medium_m", 20.0)),
        quality_floor=float(risk.get("quality_floor", 0.35)),
        class_weights=dict(risk.get("class_weights") or {}) or RiskConfig().class_weights,
    )

    return PipelineConfig(
        mode=mode,
        device=device,
        strict_models=bool(inference.get("strict_models", False)),
        input_width=input_width,
        input_height=input_height,
        frame_skip=int(inference.get("frame_skip", 0)),
        detection=detection_config,
        lanes=lane_config,
        signs=sign_config,
        depth=depth_config,
        tracking=tracker_config,
        risk=risk_config,
        depth_backend=str(depth.get("backend", "auto")),
        detector_weights=detector_path,
        depth_weights=depth_path,
        enable_lanes=lane_config.enabled,
        enable_signs=sign_config.enabled,
        enable_depth=depth_config.enabled,
        enable_tracking=bool(tracking.get("enabled", True)),
        enable_risk=risk_config.enabled,
    )
