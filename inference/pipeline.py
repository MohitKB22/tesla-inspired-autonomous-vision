"""Perception pipeline orchestration.

Wires the six stages together and produces one :class:`~ml.types.FrameEvent` per
processed frame:

    frame -> preprocess -> detect -> lanes -> signs -> depth -> track -> risk

Responsibilities that belong here rather than in any single stage:

* **Depth/track association.** Depth is computed per *detection*; risk needs it
  per *track*. The pipeline matches them by IoU, which is the only place that
  knows about both.
* **Resolution handling.** Inference runs at the configured working resolution,
  but every coordinate emitted is scaled back to the *source* frame so the
  frontend can overlay them on the original video without knowing anything about
  the pipeline's internals.
* **Timing and FPS.** Per-stage latency, plus a rolling FPS estimate.
* **Failure isolation.** A stage that throws degrades that stage for that frame;
  it does not kill the job. Detection failure is the exception - without it the
  frame has no content, so the error propagates.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any

import cv2
import numpy as np

from inference.config import PipelineConfig
from ml.base import ModelInfo
from ml.depth import build_depth_estimator
from ml.detection import build_detector
from ml.lanes import build_lane_detector
from ml.risk import build_risk_estimator
from ml.tracking import build_tracker
from ml.traffic_signs import annotate_detections_with_signs, build_sign_recognizer
from ml.types import (
    Detection,
    FrameEvent,
    LaneResult,
    RiskAssessment,
    RiskLevel,
    SignDetection,
    StageTiming,
    Track,
)

logger = logging.getLogger(__name__)


class PerceptionPipeline:
    """Runs every perception stage over a stream of frames."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        cfg = self.config

        self.detector = build_detector(
            cfg.mode, cfg.detection, strict=cfg.strict_models, device=cfg.device
        )
        self.lane_detector = build_lane_detector(cfg.mode, cfg.lanes)
        self.sign_recognizer = build_sign_recognizer(cfg.mode, cfg.signs)
        self.depth_estimator = build_depth_estimator(
            cfg.mode,
            cfg.depth,
            backend=cfg.depth_backend,
            weights_path=cfg.depth_weights,
            device=cfg.device,
            strict=cfg.strict_models,
        )
        self.tracker = build_tracker(cfg.mode, cfg.tracking)
        self.risk_estimator = build_risk_estimator(cfg.mode, cfg.risk)

        self._frame_times: deque[float] = deque(maxlen=30)
        self._processed = 0
        self._skipped = 0
        self._errors = 0
        self._latencies: deque[float] = deque(maxlen=300)

    # ------------------------------------------------------------------ meta

    def model_info(self) -> list[ModelInfo]:
        """Metadata for every active backend, for ``GET /api/models``."""
        return [
            self.detector.info,
            self.lane_detector.info,
            self.sign_recognizer.info,
            self.depth_estimator.info,
            self.tracker.info,
            self.risk_estimator.info,
        ]

    @property
    def is_ready(self) -> bool:
        """True when every stage reports itself available."""
        return all(info.available for info in self.model_info())

    def stats(self) -> dict[str, Any]:
        latencies = sorted(self._latencies)
        return {
            "frames_processed": self._processed,
            "frames_skipped": self._skipped,
            "stage_errors": self._errors,
            "fps": round(self._current_fps(), 2),
            "latency_ms_p50": round(_percentile(latencies, 50), 2),
            "latency_ms_p95": round(_percentile(latencies, 95), 2),
            "active_tracks": getattr(self.tracker, "active_track_count", 0),
        }

    def warmup(self) -> None:
        """Warm every stage so the first real frame is representative."""
        for stage in (self.detector, self.depth_estimator):
            try:
                stage.warmup()
            except Exception as exc:
                logger.warning("warmup failed for %s: %s", type(stage).__name__, exc)

    def reset(self) -> None:
        """Clear all temporal state. Call between jobs."""
        for stage in (
            self.detector,
            self.lane_detector,
            self.depth_estimator,
            self.tracker,
            self.risk_estimator,
        ):
            reset = getattr(stage, "reset", None)
            if callable(reset):
                reset()
        self._frame_times.clear()
        self._latencies.clear()
        self._processed = 0
        self._skipped = 0
        self._errors = 0

    def close(self) -> None:
        """Release resources held by any stage."""
        for stage in (
            self.detector,
            self.lane_detector,
            self.sign_recognizer,
            self.depth_estimator,
            self.tracker,
            self.risk_estimator,
        ):
            try:
                stage.close()
            except Exception as exc:
                logger.warning("close failed for %s: %s", type(stage).__name__, exc)

    # ------------------------------------------------------------ preprocess

    def preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Resize to the working resolution.

        Returns ``(working_frame, scale_x, scale_y)`` where the scales map
        working-space coordinates back to source-space.
        """
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        source_h, source_w = frame.shape[:2]
        target_w, target_h = self.config.input_width, self.config.input_height

        if (source_w, source_h) == (target_w, target_h):
            return frame, 1.0, 1.0

        # A plain resize (not letterbox) keeps the mapping a pure scale, which
        # makes overlay alignment in the browser trivial and exact.
        working = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return working, source_w / target_w, source_h / target_h

    # -------------------------------------------------------------- main step

    def process_frame(
        self,
        frame: np.ndarray,
        frame_id: int = 0,
        timestamp: float = 0.0,
    ) -> FrameEvent:
        """Run every enabled stage over one frame.

        All geometry in the returned event is in **source frame coordinates**.
        """
        if frame is None or frame.size == 0:
            raise ValueError("cannot process an empty frame")

        started = time.perf_counter()
        timings = StageTiming()
        source_h, source_w = frame.shape[:2]
        working, scale_x, scale_y = self.preprocess(frame)
        work_h, work_w = working.shape[:2]

        # --- Detection (fatal if it fails: the frame has no content without it)
        stage_start = time.perf_counter()
        detections = self.detector.detect(working, frame_id, timestamp)
        timings.detection_ms = _elapsed_ms(stage_start)

        # --- Lanes
        lanes = LaneResult(reason="lane detection disabled")
        if self.config.enable_lanes:
            stage_start = time.perf_counter()
            lanes = self._safe(
                lambda: self.lane_detector.detect(working),
                "lanes",
                LaneResult(degraded=True, reason="lane stage raised an exception"),
            )
            timings.lanes_ms = _elapsed_ms(stage_start)

        # --- Signs / lights
        signs: list[SignDetection] = []
        if self.config.enable_signs:
            stage_start = time.perf_counter()
            signs = self._safe(
                lambda: self.sign_recognizer.recognize(working, detections), "traffic_signs", []
            )
            annotate_detections_with_signs(detections, signs)
            timings.signs_ms = _elapsed_ms(stage_start)

        # --- Depth
        depths: list[Any] = []
        if self.config.enable_depth:
            stage_start = time.perf_counter()
            depths = self._safe(
                lambda: self.depth_estimator.estimate(working, detections), "depth", []
            )
            timings.depth_ms = _elapsed_ms(stage_start)

        # --- Tracking
        tracks: list[Track] = []
        if self.config.enable_tracking:
            stage_start = time.perf_counter()
            tracks = self._safe(
                lambda: self.tracker.update(detections, frame_id, timestamp), "tracking", []
            )
            self._attach_depth_to_tracks(tracks, detections, depths, timestamp)
            timings.tracking_ms = _elapsed_ms(stage_start)

        # --- Risk (uses working-space geometry, consistent with tracks/lanes)
        risk = RiskAssessment(level=RiskLevel.UNKNOWN, reason="risk estimation disabled")
        risk_events: list[RiskAssessment] = []
        if self.config.enable_risk:
            stage_start = time.perf_counter()
            risk, risk_events = self._safe(
                lambda: self.risk_estimator.assess(tracks, lanes, (work_h, work_w), timestamp),
                "risk",
                (
                    RiskAssessment(
                        level=RiskLevel.UNKNOWN, reason="risk stage raised an exception"
                    ),
                    [],
                ),
            )
            timings.risk_ms = _elapsed_ms(stage_start)

        # --- Rescale everything to source coordinates
        if scale_x != 1.0 or scale_y != 1.0:
            _rescale_detections(detections, scale_x, scale_y)
            _rescale_signs(signs, scale_x, scale_y)
            _rescale_tracks(tracks, scale_x, scale_y)
            _rescale_lanes(lanes, scale_x, scale_y)

        latency_ms = _elapsed_ms(started)
        timings.total_ms = latency_ms
        self._latencies.append(latency_ms)
        self._frame_times.append(time.perf_counter())
        self._processed += 1

        return FrameEvent(
            frame_id=frame_id,
            timestamp=timestamp,
            fps=self._current_fps(),
            latency_ms=latency_ms,
            width=source_w,
            height=source_h,
            objects=detections,
            lanes=lanes,
            signs=signs,
            tracks=tracks,
            risk=risk,
            risk_events=risk_events,
            timings=timings,
            mode=self.config.mode,
            demo=self.config.is_demo,
        )

    def should_process(self, frame_index: int) -> bool:
        """Frame-skipping gate. ``frame_skip=1`` processes every second frame."""
        skip = self.config.frame_skip
        if skip <= 0:
            return True
        if frame_index % (skip + 1) == 0:
            return True
        self._skipped += 1
        return False

    # ------------------------------------------------------------- internals

    def _safe(self, call: Any, stage: str, fallback: Any) -> Any:
        """Run a stage, degrading to ``fallback`` on error rather than failing."""
        try:
            return call()
        except Exception as exc:
            self._errors += 1
            logger.warning("stage '%s' failed on this frame: %s", stage, exc, exc_info=False)
            return fallback

    def _attach_depth_to_tracks(
        self,
        tracks: list[Track],
        detections: list[Detection],
        depths: list[Any],
        timestamp: float,
    ) -> None:
        """Match per-detection depth onto tracks by best IoU.

        Depth is estimated per detection, but risk reasons over tracks. Matching
        by IoU is correct here because the tracker's reported box for a matched
        track is the Kalman posterior, which sits almost exactly on its detection.
        Tracks that coasted this frame (no detection) keep their previous depth.
        """
        if not tracks or not detections or not depths:
            return

        for track in tracks:
            best_iou, best_index = 0.0, -1
            for index, detection in enumerate(detections):
                if detection.class_name != track.class_name:
                    continue
                overlap = track.bbox.iou(detection.bbox)
                if overlap > best_iou:
                    best_iou, best_index = overlap, index

            if best_index < 0 or best_iou < 0.2 or best_index >= len(depths):
                continue

            estimate = depths[best_index]
            attach = getattr(self.tracker, "attach_depth", None)
            if callable(attach):
                track.velocity_mps = attach(track.track_id, estimate, timestamp)
            track.depth = estimate

    def _current_fps(self) -> float:
        """Rolling FPS from recent wall-clock frame completions."""
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        if span <= 0:
            return 0.0
        return (len(self._frame_times) - 1) / span


# --------------------------------------------------------------------- utils


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _percentile(sorted_values: list[float], percentile: float) -> float:
    if not sorted_values:
        return 0.0
    index = round((percentile / 100.0) * (len(sorted_values) - 1))
    return sorted_values[max(0, min(index, len(sorted_values) - 1))]


def _rescale_detections(detections: list[Detection], sx: float, sy: float) -> None:
    for det in detections:
        det.bbox = det.bbox.scale(sx, sy)


def _rescale_signs(signs: list[SignDetection], sx: float, sy: float) -> None:
    for sign in signs:
        sign.bbox = sign.bbox.scale(sx, sy)


def _rescale_tracks(tracks: list[Track], sx: float, sy: float) -> None:
    for track in tracks:
        track.bbox = track.bbox.scale(sx, sy)
        track.velocity_px = (track.velocity_px[0] * sx, track.velocity_px[1] * sy)
        track.trajectory = [(x * sx, y * sy) for x, y in track.trajectory]


def _rescale_lanes(lanes: LaneResult, sx: float, sy: float) -> None:
    for lane in lanes.lanes:
        lane.points = [(x * sx, y * sy) for x, y in lane.points]
        # The polynomial was fitted in working space; its coefficients are not
        # simply scalable, so they are cleared rather than left misleading.
        # Rendering uses `points`, which are correct in source space.
        lane.coefficients = []
    if lanes.lane_center_x is not None:
        lanes.lane_center_x *= sx
    if lanes.lane_offset_px is not None:
        lanes.lane_offset_px *= sx
