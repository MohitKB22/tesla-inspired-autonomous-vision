"""Pydantic request/response schemas.

These are the API's public contract, kept separate from the ML dataclasses so
the two can evolve independently. Every field that can legitimately be unknown is
``Optional`` with a default of ``None`` - the API never substitutes a zero for a
missing measurement.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DISCLAIMER = "Research / Simulation Only - Not for Real-World Driving"


class ErrorDetail(BaseModel):
    """Structured error body returned for every non-2xx response."""

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "error": "unsupported_media_type",
            "message": "Unsupported file extension '.exe'. Allowed: .mp4, .avi, .mov",
            "request_id": "3f9a1c2e8b7d4a10",
            "status_code": 415,
        }
    })

    error: str = Field(description="Stable machine-readable error code")
    message: str = Field(description="Human-readable explanation")
    request_id: str | None = Field(default=None, description="Correlates with server logs")
    status_code: int
    details: dict[str, Any] | None = None


# --------------------------------------------------------------------- health


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    app: str
    version: str
    env: str
    disclaimer: str = DISCLAIMER


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded", "not_ready"]
    mode: str
    device: str
    stages_ready: int
    stages_total: int
    issues: list[str] = Field(default_factory=list)
    active_jobs: int = 0
    disclaimer: str = DISCLAIMER


# --------------------------------------------------------------------- models


class ModelInfoResponse(BaseModel):
    name: str
    stage: str
    backend: str
    version: str
    available: bool
    status: Literal["ready", "unavailable"]
    device: str
    weights_path: str | None = None
    checksum: str | None = None
    error: str | None = None
    warmed_up: bool = False
    limitations: list[str] = Field(default_factory=list)
    degraded_from: str | None = Field(
        default=None,
        description="Set when this backend was substituted for a requested one",
    )
    degraded_reason: str | None = None


class ModelsResponse(BaseModel):
    mode: str
    device_requested: str
    device_resolved: str
    strict_models: bool
    all_available: bool
    models: list[ModelInfoResponse]
    disclaimer: str = DISCLAIMER


# ------------------------------------------------------------------- datasets


class DatasetResponse(BaseModel):
    name: str
    adapter: str
    available: bool
    root: str | None = None
    license: str
    url: str
    splits: list[str] = Field(default_factory=list)
    supports: dict[str, bool] = Field(
        default_factory=dict,
        description="Which annotation types this dataset provides",
    )
    setup_hint: str | None = None


class DatasetsResponse(BaseModel):
    dataset_root: str
    datasets: list[DatasetResponse]
    samples: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------ inference


class BoundingBox(BaseModel):
    """``[x1, y1, x2, y2]`` in source-frame pixel coordinates."""

    model_config = ConfigDict(json_schema_extra={"example": [412.5, 233.1, 588.0, 361.7]})


class DetectionSchema(BaseModel):
    bbox: list[float] = Field(min_length=4, max_length=4)
    confidence: float = Field(ge=0.0, le=1.0)
    class_name: str
    class_id: int
    frame_id: int
    timestamp: float
    attributes: dict[str, Any] = Field(default_factory=dict)


class LaneLineSchema(BaseModel):
    side: str
    points: list[list[float]]
    coefficients: list[float]
    confidence: float
    support: int


class LaneSchema(BaseModel):
    lanes: list[LaneLineSchema] = Field(default_factory=list)
    lane_confidence: float = 0.0
    ego_lane: Literal["left", "center", "right", "unknown"] = "unknown"
    lane_center_x: float | None = None
    lane_offset_px: float | None = None
    degraded: bool = False
    reason: str = ""


class SignSchema(BaseModel):
    bbox: list[float]
    confidence: float
    sign_type: str
    light_state: Literal["red", "yellow", "green", "unknown"]
    value: str | None = None


class DepthSchema(BaseModel):
    distance_m: float | None = Field(
        default=None,
        description="Estimated distance. Null when unavailable - never zero-filled.",
    )
    metric: bool = Field(
        default=False,
        description="False when the camera is uncalibrated; the value is then relative.",
    )
    quality: float = 0.0
    method: str = "unavailable"


class TrackSchema(BaseModel):
    track_id: int
    class_name: str
    bbox: list[float]
    confidence: float
    age: int
    hits: int
    time_since_update: int
    last_seen: float
    frame_id: int
    depth: DepthSchema | None = None
    distance_m: float | None = None
    velocity_px: list[float]
    velocity_mps: float | None = Field(
        default=None, description="Range rate; negative means closing. Null if unknown."
    )
    confirmed: bool
    trajectory: list[list[float]] = Field(default_factory=list)


class RiskSchema(BaseModel):
    level: Literal["LOW", "MEDIUM", "HIGH", "UNKNOWN"]
    risk: Literal["LOW", "MEDIUM", "HIGH", "UNKNOWN"]
    score: float
    ttc_seconds: float | None = Field(
        default=None, description="Only present when mathematically valid"
    )
    reason: str = Field(description="Why this level was produced - always populated")
    quality: float
    track_id: int | None = None
    class_name: str | None = None
    timestamp: float
    factors: dict[str, float] = Field(default_factory=dict)


class TimingSchema(BaseModel):
    detection_ms: float = 0.0
    lanes_ms: float = 0.0
    signs_ms: float = 0.0
    depth_ms: float = 0.0
    tracking_ms: float = 0.0
    risk_ms: float = 0.0
    total_ms: float = 0.0


class FrameEventSchema(BaseModel):
    """The WebSocket payload, and the body of a single-image inference."""

    frame_id: int
    timestamp: float
    fps: float = 0.0
    latency_ms: float = 0.0
    width: int
    height: int
    objects: list[DetectionSchema] = Field(default_factory=list)
    lanes: LaneSchema = Field(default_factory=LaneSchema)
    signs: list[SignSchema] = Field(default_factory=list)
    tracks: list[TrackSchema] = Field(default_factory=list)
    risk: RiskSchema
    risk_events: list[RiskSchema] = Field(default_factory=list)
    timings: TimingSchema = Field(default_factory=TimingSchema)
    mode: str
    demo: bool = Field(
        default=False, description="True only for synthetic demo-mode results"
    )
    counts: dict[str, int] = Field(default_factory=dict)
    dropped_events: int | None = Field(
        default=None,
        description="Set when this client's queue overflowed and frames were dropped",
    )


class SourceInfoSchema(BaseModel):
    kind: str
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float


class JobSummarySchema(BaseModel):
    frames_processed: int = 0
    frames_skipped: int = 0
    total_detections: int = 0
    unique_tracks: int = 0
    class_counts: dict[str, int] = Field(default_factory=dict)
    risk_counts: dict[str, int] = Field(default_factory=dict)
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_fps: float = 0.0
    lane_detection_rate: float = 0.0
    stage_errors: int = 0


class JobResponse(BaseModel):
    job_id: str
    status: Literal["pending", "running", "completed", "failed", "cancelled"]
    source: dict[str, Any] = Field(default_factory=dict)
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    duration_seconds: float | None = None
    progress: float = 0.0
    error: str | None = None
    mode: str
    demo: bool = False
    summary: JobSummarySchema = Field(default_factory=JobSummarySchema)
    websocket_url: str | None = None


class JobResultsResponse(JobResponse):
    events: list[dict[str, Any]] = Field(default_factory=list)
    events_returned: int = 0
    events_available: int = 0
    risk_timeline: list[dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER


class StartJobRequest(BaseModel):
    """Start inference on an upload, a bundled sample, or a dataset sample."""

    model_config = ConfigDict(json_schema_extra={
        "example": {"source": "sample:sample_drive.mp4", "max_frames": 300}
    })

    source: str = Field(
        description=(
            "One of: 'sample:<filename>' for bundled media, 'upload:<id>' for a "
            "prior upload, or 'dataset:<name>/<relative-path>'."
        )
    )
    max_frames: int | None = Field(
        default=None, ge=1, le=100_000, description="Cap the number of frames processed"
    )
    fps: float = Field(
        default=10.0, gt=0, le=240, description="Assumed fps for image-sequence sources"
    )


class UploadResponse(BaseModel):
    upload_id: str
    filename: str
    size_bytes: int
    kind: Literal["video", "image"]
    job_id: str | None = None
    websocket_url: str | None = None


class StopJobRequest(BaseModel):
    job_id: str


class ConfigResponse(BaseModel):
    app: dict[str, Any]
    pipeline: dict[str, Any]
    limits: dict[str, Any]
    settings: dict[str, Any]
    disclaimer: str = DISCLAIMER
