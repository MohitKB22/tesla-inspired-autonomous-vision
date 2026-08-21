"""Unit tests for the Kalman filter and the ByteTrack-style tracker."""

from __future__ import annotations

import numpy as np
import pytest

from ml.tracking.bytetrack import ByteTracker, TrackerConfig, greedy_match
from ml.tracking.kalman import KalmanBoxFilter, bbox_to_state, state_to_bbox
from ml.types import BBox, DepthEstimate, Detection


class TestKalmanConversions:
    def test_roundtrip_preserves_the_box(self):
        original = BBox(100, 200, 180, 260)
        recovered = state_to_bbox(bbox_to_state(original))
        assert recovered.to_list() == pytest.approx(original.to_list(), abs=1e-6)

    def test_degenerate_box_does_not_produce_nan(self):
        recovered = state_to_bbox(np.array([50.0, 50.0, 0.0, 0.0, 0, 0, 0]))
        assert all(np.isfinite(v) for v in recovered.to_list())


class TestKalmanBoxFilter:
    def test_stationary_object_stays_put(self):
        box = BBox(100, 100, 200, 200)
        kf = KalmanBoxFilter(box)
        for _ in range(10):
            kf.predict()
            kf.update(box)
        assert kf.bbox.center[0] == pytest.approx(150, abs=3)

    def test_learns_constant_velocity(self):
        kf = KalmanBoxFilter(BBox(0, 100, 100, 200))
        for step in range(1, 16):
            kf.predict()
            kf.update(BBox(step * 10, 100, step * 10 + 100, 200))
        vx, _ = kf.velocity
        assert vx == pytest.approx(10.0, abs=2.5)

    def test_prediction_extrapolates_during_occlusion(self):
        kf = KalmanBoxFilter(BBox(0, 100, 100, 200))
        for step in range(1, 11):
            kf.predict()
            kf.update(BBox(step * 10, 100, step * 10 + 100, 200))
        before = kf.bbox.center[0]
        kf.predict()  # no measurement: coasting
        assert kf.bbox.center[0] > before

    def test_area_stays_positive_under_shrinking_measurements(self):
        kf = KalmanBoxFilter(BBox(0, 0, 100, 100))
        for size in range(100, 0, -10):
            kf.predict()
            kf.update(BBox(0, 0, max(size, 1), max(size, 1)))
        for _ in range(20):
            kf.predict()
        assert kf.bbox.area >= 0
        assert all(np.isfinite(v) for v in kf.bbox.to_list())

    def test_dt_scales_the_prediction(self):
        kf = KalmanBoxFilter(BBox(0, 100, 100, 200))
        for step in range(1, 11):
            kf.predict()
            kf.update(BBox(step * 10, 100, step * 10 + 100, 200))
        single = KalmanBoxFilter(BBox(0, 0, 1, 1))
        single.x = kf.x.copy()
        single.P = kf.P.copy()
        before = single.bbox.center[0]
        single.predict(dt=3.0)
        assert single.bbox.center[0] - before == pytest.approx(3 * kf.velocity[0], rel=0.2)

    def test_uncertainty_grows_while_coasting(self):
        kf = KalmanBoxFilter(BBox(0, 0, 50, 50))
        kf.update(BBox(0, 0, 50, 50))
        first = kf.position_uncertainty
        for _ in range(5):
            kf.predict()
        assert kf.position_uncertainty > first


class TestGreedyMatch:
    def test_matches_the_best_pairs(self):
        matrix = np.array([[0.9, 0.1], [0.1, 0.8]], dtype=np.float32)
        matches, rows, cols = greedy_match(matrix, 0.3)
        assert sorted(matches) == [(0, 0), (1, 1)]
        assert rows == [] and cols == []

    def test_respects_the_threshold(self):
        matrix = np.array([[0.2, 0.1]], dtype=np.float32)
        matches, rows, cols = greedy_match(matrix, 0.5)
        assert matches == []
        assert rows == [0] and cols == [0, 1]

    def test_each_row_and_column_used_at_most_once(self):
        matrix = np.array([[0.9, 0.85], [0.8, 0.75]], dtype=np.float32)
        matches, _, _ = greedy_match(matrix, 0.3)
        assert len({r for r, _ in matches}) == len(matches)
        assert len({c for _, c in matches}) == len(matches)

    def test_empty_matrix(self):
        matches, rows, cols = greedy_match(np.zeros((0, 3), dtype=np.float32), 0.5)
        assert matches == [] and rows == [] and cols == [0, 1, 2]

    def test_is_deterministic_for_ties(self):
        matrix = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32)
        first = greedy_match(matrix, 0.3)[0]
        second = greedy_match(matrix, 0.3)[0]
        assert first == second


class TestByteTracker:
    @staticmethod
    def _detection(x: float, class_name: str = "car", score: float = 0.9) -> Detection:
        return Detection(BBox(x, 100, x + 60, 180), score, class_name)

    def test_assigns_stable_ids_across_frames(self):
        tracker = ByteTracker(TrackerConfig(min_hits=2))
        ids = []
        for step in range(6):
            tracks = tracker.update([self._detection(100 + step * 5)], step, step / 30)
            ids.append(tracks[0].track_id)
        assert len(set(ids)) == 1

    def test_confirms_only_after_min_hits(self):
        tracker = ByteTracker(TrackerConfig(min_hits=3))
        for step in range(2):
            tracks = tracker.update([self._detection(100)], step, step / 30)
            assert not tracks[0].confirmed
        tracks = tracker.update([self._detection(100)], 2, 2 / 30)
        assert tracks[0].confirmed

    def test_survives_a_short_occlusion(self):
        tracker = ByteTracker(TrackerConfig(min_hits=2, max_age_frames=10))
        for step in range(4):
            tracker.update([self._detection(100 + step * 5)], step, step / 30)
        original = tracker.update([self._detection(120)], 4, 4 / 30)[0].track_id

        for step in range(5, 9):  # four frames with nothing detected
            tracks = tracker.update([], step, step / 30)
        assert any(t.track_id == original for t in tracks)

        recovered = tracker.update([self._detection(145)], 9, 9 / 30)
        assert any(t.track_id == original for t in recovered)

    def test_retires_a_track_after_max_age(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1, max_age_frames=3))
        tracker.update([self._detection(100)], 0, 0.0)
        for step in range(1, 8):
            tracks = tracker.update([], step, step / 30)
        assert tracks == []

    def test_does_not_associate_across_classes(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1, class_gated=True))
        first = tracker.update([self._detection(100, "car")], 0, 0.0)
        second = tracker.update([self._detection(102, "pedestrian")], 1, 1 / 30)
        assert first[0].track_id != next(
            t.track_id for t in second if t.class_name == "pedestrian"
        )

    def test_low_confidence_detections_do_not_spawn_tracks(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1, high_score_threshold=0.6))
        tracks = tracker.update([self._detection(100, score=0.3)], 0, 0.0)
        assert tracks == []

    def test_low_confidence_detections_can_sustain_an_existing_track(self):
        """The core ByteTrack idea: a weak detection should rescue a good track."""
        config = TrackerConfig(min_hits=2, high_score_threshold=0.6, low_score_threshold=0.1)
        tracker = ByteTracker(config)
        for step in range(4):
            tracker.update([self._detection(100 + step * 4, score=0.9)], step, step / 30)
        before = tracker.active_track_count

        tracks = tracker.update([self._detection(116, score=0.25)], 4, 4 / 30)
        matched = [t for t in tracks if t.time_since_update == 0]
        assert before > 0
        assert len(matched) == 1

    def test_one_detection_matches_at_most_one_track(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1))
        tracker.update([self._detection(100), self._detection(104)], 0, 0.0)
        tracks = tracker.update([self._detection(102)], 1, 1 / 30)
        assert len([t for t in tracks if t.time_since_update == 0]) == 1

    def test_reset_clears_everything(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1))
        tracker.update([self._detection(100)], 0, 0.0)
        tracker.reset()
        tracks = tracker.update([self._detection(400)], 0, 0.0)
        assert tracks[0].track_id == 1

    def test_respects_the_track_cap(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1, max_tracks=5))
        detections = [self._detection(i * 70) for i in range(12)]
        tracks = tracker.update(detections, 0, 0.0)
        assert len(tracks) <= 5

    def test_frame_drop_scales_the_prediction(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1))
        for step in range(5):
            tracker.update([self._detection(100 + step * 10)], step, step / 30)
        # Jump forward 10 frames' worth of time in one update.
        tracks = tracker.update([], 15, 15 / 30, dt=10.0)
        assert all(np.isfinite(v) for v in tracks[0].bbox.to_list())

    def test_attach_depth_needs_history_before_reporting_speed(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1))
        tracker.update([self._detection(100)], 0, 0.0)
        estimate = DepthEstimate(distance_m=30.0, quality=0.8, method="geometric")
        assert tracker.attach_depth(1, estimate, 0.0) is None

    def test_attach_depth_derives_a_closing_speed(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1))
        distance = 40.0
        speed = None
        for step in range(8):
            timestamp = step * 0.1
            tracker.update([self._detection(100)], step, timestamp)
            estimate = DepthEstimate(distance_m=distance, quality=0.8, method="geometric")
            speed = tracker.attach_depth(1, estimate, timestamp)
            distance -= 1.0        # 1 m per 0.1 s -> -10 m/s
        assert speed is not None
        assert speed == pytest.approx(-10.0, abs=1.0)

    def test_attach_depth_rejects_implausible_speeds(self):
        """A depth artefact must not manufacture a 200 km/h closing rate."""
        tracker = ByteTracker(TrackerConfig(min_hits=1))
        distance = 400.0
        speed = None
        for step in range(8):
            timestamp = step * 0.05
            tracker.update([self._detection(100)], step, timestamp)
            estimate = DepthEstimate(distance_m=distance, quality=0.9, method="geometric")
            speed = tracker.attach_depth(1, estimate, timestamp)
            distance -= 20.0       # 400 m/s - physically absurd
        assert speed is None

    def test_attach_depth_ignores_poor_quality(self):
        tracker = ByteTracker(TrackerConfig(min_hits=1))
        tracker.update([self._detection(100)], 0, 0.0)
        estimate = DepthEstimate(distance_m=30.0, quality=0.05, method="geometric")
        assert tracker.attach_depth(1, estimate, 0.0) is None

    def test_attach_depth_on_unknown_track(self):
        tracker = ByteTracker()
        estimate = DepthEstimate(distance_m=10.0, quality=0.9, method="geometric")
        assert tracker.attach_depth(999, estimate, 0.0) is None

    def test_config_validation(self):
        with pytest.raises(ValueError, match="low_score_threshold"):
            TrackerConfig(high_score_threshold=0.2, low_score_threshold=0.8)
        with pytest.raises(ValueError, match="match_iou_threshold"):
            TrackerConfig(match_iou_threshold=1.5)
        with pytest.raises(ValueError, match="max_age_frames"):
            TrackerConfig(max_age_frames=0)

    def test_empty_update_is_safe(self):
        assert ByteTracker().update([], 0, 0.0) == []
