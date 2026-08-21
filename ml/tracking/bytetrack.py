"""ByteTrack-style multi-object tracker.

The core idea of ByteTrack: do **not** throw away low-confidence detections.
Associate high-confidence detections first, then give the leftover tracks a
second chance to match against the low-confidence pool. Occluded and distant
objects usually produce exactly those weak detections, so this recovers tracks
that a single-threshold tracker drops - which in turn stabilises the temporal
evidence the risk stage depends on.

Association uses greedy IoU matching (highest IoU first) rather than the
Hungarian algorithm. For IoU-gated single-frame association the two agree in the
overwhelming majority of cases, and greedy avoids a SciPy dependency while
staying deterministic - which matters for reproducible tests.

Handled explicitly:

* **Occlusion / temporary disappearance** - tracks coast on Kalman prediction for
  ``max_age_frames`` before removal.
* **Duplicate detections** - a detection can match at most one track per frame.
* **Frame drops** - ``dt`` scales the prediction step, so a skipped frame does
  not corrupt the velocity estimate.
* **Class switching** - association is class-gated, so a car cannot inherit a
  pedestrian's ID.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ml.base import ModelInfo, ObjectTracker
from ml.detection.nms import iou_matrix
from ml.tracking.kalman import KalmanBoxFilter
from ml.types import BBox, DepthEstimate, Detection, Track


@dataclass
class TrackerConfig:
    """Tuning parameters for the tracker."""

    high_score_threshold: float = 0.5
    low_score_threshold: float = 0.15
    match_iou_threshold: float = 0.25
    #: Frames a track survives without any association before removal.
    max_age_frames: int = 30
    #: Associations required before a track is reported as confirmed.
    min_hits: int = 3
    max_tracks: int = 200
    #: Gate association by class label.
    class_gated: bool = True
    #: Number of trajectory points retained per track.
    trajectory_length: int = 32

    def __post_init__(self) -> None:
        if self.low_score_threshold > self.high_score_threshold:
            raise ValueError("low_score_threshold must be <= high_score_threshold")
        if not 0.0 <= self.match_iou_threshold <= 1.0:
            raise ValueError("match_iou_threshold must be in [0, 1]")
        if self.max_age_frames < 1:
            raise ValueError("max_age_frames must be >= 1")
        if self.min_hits < 1:
            raise ValueError("min_hits must be >= 1")


@dataclass
class _TrackState:
    """Internal per-track bookkeeping."""

    track_id: int
    class_name: str
    filter: KalmanBoxFilter
    confidence: float
    age: int = 0
    hits: int = 1
    time_since_update: int = 0
    last_seen: float = 0.0
    frame_id: int = 0
    confirmed: bool = False
    depth: DepthEstimate | None = None
    velocity_mps: float | None = None
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    #: Recent (timestamp, distance) pairs used for closing-speed estimation.
    distance_history: list[tuple[float, float]] = field(default_factory=list)


def greedy_match(
    cost_iou: np.ndarray, threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedily pair rows and columns by descending IoU.

    Args:
        cost_iou: ``(n_tracks, n_detections)`` IoU matrix.
        threshold: minimum IoU for a pair to be accepted.

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)`` where ``matches`` is a list
        of ``(row, col)`` index pairs.
    """
    n_rows, n_cols = cost_iou.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    matches: list[tuple[int, int]] = []
    used_rows: set[int] = set()
    used_cols: set[int] = set()

    # Sort all candidate pairs once, descending by IoU. Ties break by flat index
    # for determinism.
    flat_order = np.argsort(-cost_iou, axis=None, kind="stable")
    for flat_index in flat_order:
        row, col = np.unravel_index(flat_index, cost_iou.shape)
        row, col = int(row), int(col)
        if cost_iou[row, col] < threshold:
            break  # everything after this is worse
        if row in used_rows or col in used_cols:
            continue
        matches.append((row, col))
        used_rows.add(row)
        used_cols.add(col)

    unmatched_rows = [r for r in range(n_rows) if r not in used_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in used_cols]
    return matches, unmatched_rows, unmatched_cols


class ByteTracker(ObjectTracker):
    """Two-stage IoU tracker with Kalman motion prediction."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._tracks: list[_TrackState] = []
        self._next_id = 1
        self._last_timestamp: float | None = None

    # ------------------------------------------------------------------ info

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name="bytetrack-greedy",
            stage="tracking",
            backend="bytetrack",
            version="1.0.0",
            available=True,
            device="cpu",
            limitations=[
                "Motion-only association: no appearance/re-identification "
                "embedding, so IDs can switch after a long full occlusion or "
                "when two same-class objects cross.",
                "Greedy assignment can be marginally worse than Hungarian in "
                "dense, heavily-overlapping scenes.",
                "Constant-velocity model; hard braking or sharp cut-ins are "
                "tracked with a lag of a few frames.",
            ],
        )

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_timestamp = None

    @property
    def active_track_count(self) -> int:
        return len([t for t in self._tracks if t.confirmed])

    # ------------------------------------------------------------------ update

    def update(
        self,
        detections: list[Detection],
        frame_id: int = 0,
        timestamp: float = 0.0,
        dt: float | None = None,
    ) -> list[Track]:
        cfg = self.config

        # Frames elapsed since the last update. Derived from timestamps when
        # available so frame skipping does not corrupt velocities.
        if dt is None:
            if self._last_timestamp is not None and timestamp > self._last_timestamp:
                elapsed = timestamp - self._last_timestamp
                dt = max(1.0, elapsed * 30.0)  # assume ~30fps nominal spacing
            else:
                dt = 1.0
        dt = float(np.clip(dt, 0.1, 10.0))
        self._last_timestamp = timestamp

        # 1. Predict every existing track forward.
        for track in self._tracks:
            track.filter.predict(dt)
            track.age += 1
            track.time_since_update += 1

        # 2. Split detections by confidence (the "BYTE" idea).
        high = [d for d in detections if d.confidence >= cfg.high_score_threshold]
        low = [
            d for d in detections
            if cfg.low_score_threshold <= d.confidence < cfg.high_score_threshold
        ]

        remaining = list(range(len(self._tracks)))

        # 3. First association: all tracks vs high-confidence detections.
        remaining, unmatched_high = self._associate(remaining, high, timestamp, frame_id)

        # 4. Second association: still-unmatched tracks vs the low-confidence
        #    pool. Only recently-seen tracks participate - a long-lost track
        #    should not be revived by a weak detection.
        recent = [i for i in remaining if self._tracks[i].time_since_update <= 2]
        recent_set = set(recent)
        stale = [i for i in remaining if i not in recent_set]
        recent_left, _ = self._associate(recent, low, timestamp, frame_id)
        remaining = stale + recent_left

        # 5. Spawn tracks from unmatched high-confidence detections only.
        for det in unmatched_high:
            self._spawn(det, timestamp, frame_id)

        # 6. Retire tracks that have coasted too long.
        self._tracks = [t for t in self._tracks if t.time_since_update <= cfg.max_age_frames]

        # 7. Enforce the cap, keeping the most-established tracks.
        if len(self._tracks) > cfg.max_tracks:
            self._tracks.sort(key=lambda t: (t.confirmed, t.hits), reverse=True)
            self._tracks = self._tracks[: cfg.max_tracks]

        return self._to_public_tracks(frame_id, timestamp)

    # ------------------------------------------------------------- internals

    def _associate(
        self,
        track_indices: list[int],
        detections: list[Detection],
        timestamp: float,
        frame_id: int,
    ) -> tuple[list[int], list[Detection]]:
        """Match a subset of tracks to a detection pool.

        Returns ``(still_unmatched_track_indices, unmatched_detections)``.
        """
        if not track_indices or not detections:
            return list(track_indices), list(detections)

        track_boxes = np.array(
            [self._tracks[i].filter.bbox.to_list() for i in track_indices], dtype=np.float32
        )
        det_boxes = np.array([d.bbox.to_list() for d in detections], dtype=np.float32)
        ious = iou_matrix(track_boxes, det_boxes)

        # Class gating: forbid cross-class association outright.
        if self.config.class_gated:
            for row, track_index in enumerate(track_indices):
                track_class = self._tracks[track_index].class_name
                for col, det in enumerate(detections):
                    if det.class_name != track_class:
                        ious[row, col] = 0.0

        matches, unmatched_rows, unmatched_cols = greedy_match(
            ious, self.config.match_iou_threshold
        )

        for row, col in matches:
            self._update_track(
                self._tracks[track_indices[row]], detections[col], timestamp, frame_id
            )

        return (
            [track_indices[r] for r in unmatched_rows],
            [detections[c] for c in unmatched_cols],
        )

    def _update_track(
        self, track: _TrackState, detection: Detection, timestamp: float, frame_id: int
    ) -> None:
        """Fold a matched detection into a track."""
        track.filter.update(detection.bbox)
        track.hits += 1
        track.time_since_update = 0
        track.last_seen = timestamp
        track.frame_id = frame_id
        # Smooth confidence so one weak frame does not tank a solid track.
        track.confidence = 0.7 * track.confidence + 0.3 * detection.confidence
        if track.hits >= self.config.min_hits:
            track.confirmed = True

        track.trajectory.append(track.filter.bbox.bottom_center)
        if len(track.trajectory) > self.config.trajectory_length:
            track.trajectory.pop(0)

    def _spawn(self, detection: Detection, timestamp: float, frame_id: int) -> None:
        """Create a new tentative track."""
        track = _TrackState(
            track_id=self._next_id,
            class_name=detection.class_name,
            filter=KalmanBoxFilter(detection.bbox),
            confidence=detection.confidence,
            last_seen=timestamp,
            frame_id=frame_id,
            confirmed=self.config.min_hits <= 1,
        )
        track.trajectory.append(detection.bbox.bottom_center)
        self._tracks.append(track)
        self._next_id += 1

    def _to_public_tracks(self, frame_id: int, timestamp: float) -> list[Track]:
        """Project internal state into the public :class:`Track` dataclass."""
        result: list[Track] = []
        for state in self._tracks:
            bbox: BBox = state.filter.bbox
            vx, vy = state.filter.velocity
            result.append(
                Track(
                    track_id=state.track_id,
                    class_name=state.class_name,
                    bbox=bbox,
                    confidence=float(np.clip(state.confidence, 0.0, 1.0)),
                    age=state.age,
                    hits=state.hits,
                    time_since_update=state.time_since_update,
                    last_seen=state.last_seen,
                    frame_id=frame_id,
                    depth=state.depth,
                    velocity_px=(vx, vy),
                    velocity_mps=state.velocity_mps,
                    confirmed=state.confirmed,
                    trajectory=list(state.trajectory),
                )
            )
        return result

    # ------------------------------------------------------------- depth link

    def attach_depth(
        self, track_id: int, depth: DepthEstimate, timestamp: float
    ) -> float | None:
        """Attach a depth estimate to a track and derive its closing speed.

        Returns the estimated longitudinal range rate in m/s (negative =
        closing), or ``None`` when there is not enough history to compute one
        honestly.

        The rate is computed by linear regression over the recent distance
        history rather than a two-point difference: monocular distance is noisy,
        and a two-point estimate would swing wildly frame to frame - which would
        in turn make the risk stage flicker.
        """
        state = next((t for t in self._tracks if t.track_id == track_id), None)
        if state is None:
            return None

        state.depth = depth
        if depth.distance_m is None:
            return None

        # Only trust reasonably good depth for velocity.
        if depth.quality < 0.25:
            return None

        state.distance_history.append((timestamp, depth.distance_m))
        if len(state.distance_history) > 12:
            state.distance_history.pop(0)

        if len(state.distance_history) < 4:
            return None

        times = np.array([t for t, _ in state.distance_history], dtype=np.float64)
        distances = np.array([d for _, d in state.distance_history], dtype=np.float64)
        span = float(times[-1] - times[0])
        if span < 0.15:      # too short a baseline to be meaningful
            return None

        try:
            slope, _ = np.polyfit(times - times[0], distances, 1)
        except (np.linalg.LinAlgError, ValueError):
            return None

        if not np.isfinite(slope):
            return None

        # Plausibility gate. A monocular range rate above ~55 m/s (roughly
        # 200 km/h of closing speed) is far more likely to be a depth artefact or
        # an ID switch than a real object, and feeding it to the risk stage would
        # manufacture a false HIGH. Report nothing rather than something wrong.
        if abs(slope) > 55.0:
            state.velocity_mps = None
            return None

        state.velocity_mps = float(slope)
        return state.velocity_mps
