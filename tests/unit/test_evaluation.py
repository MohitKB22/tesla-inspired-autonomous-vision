"""Unit tests for evaluation metrics."""

from __future__ import annotations

import pytest

from evaluation.depth_metrics import evaluate_depth
from evaluation.detection_metrics import (
    average_precision,
    evaluate_detections,
    match_detections,
)
from evaluation.lane_metrics import evaluate_lanes, lane_iou, resample_lane, tusimple_accuracy
from evaluation.report import RunContext, build_report, render_markdown
from evaluation.tracking_metrics import evaluate_tracking
from ml.types import BBox, Detection, Track


def detection(x1, y1, x2, y2, name="car", score=1.0) -> Detection:
    return Detection(BBox(x1, y1, x2, y2), score, name)


class TestMatchDetections:
    def test_perfect_match(self):
        truth = [detection(0, 0, 10, 10)]
        matches, unmatched_pred, unmatched_gt = match_detections(truth, truth, 0.5)
        assert len(matches) == 1
        assert unmatched_pred == [] and unmatched_gt == []

    def test_no_match_below_threshold(self):
        matches, unmatched_pred, unmatched_gt = match_detections(
            [detection(0, 0, 10, 10)], [detection(50, 50, 60, 60)], 0.5
        )
        assert matches == []
        assert unmatched_pred == [0] and unmatched_gt == [0]

    def test_matching_is_class_aware(self):
        matches, _, _ = match_detections(
            [detection(0, 0, 10, 10, "car")], [detection(0, 0, 10, 10, "truck")], 0.5
        )
        assert matches == []

    def test_a_ground_truth_box_is_matched_only_once(self):
        predictions = [
            detection(0, 0, 10, 10, score=0.9),
            detection(1, 1, 11, 11, score=0.8),
        ]
        matches, unmatched_pred, _ = match_detections(predictions, [detection(0, 0, 10, 10)], 0.5)
        assert len(matches) == 1
        assert unmatched_pred == [1]

    def test_higher_confidence_prediction_wins(self):
        predictions = [
            detection(5, 5, 15, 15, score=0.4),
            detection(0, 0, 10, 10, score=0.95),
        ]
        matches, _, _ = match_detections(predictions, [detection(0, 0, 10, 10)], 0.5)
        assert matches[0][0] == 1

    def test_empty_inputs(self):
        assert match_detections([], [], 0.5) == ([], [], [])


class TestAveragePrecision:
    def test_perfect_detector_scores_one(self):
        assert average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0, abs=1e-6)

    def test_no_positives_scores_zero(self):
        assert average_precision([0.9], [False], 0) == 0.0

    def test_half_recall_caps_the_score(self):
        value = average_precision([0.9], [True], 2)
        assert 0.4 < value < 0.6

    def test_ranking_matters(self):
        good = average_precision([0.9, 0.1], [True, False], 1)
        bad = average_precision([0.9, 0.1], [False, True], 1)
        assert good > bad


class TestEvaluateDetections:
    def test_perfect_predictions(self):
        truth = [[detection(0, 0, 10, 10), detection(50, 50, 60, 60)]]
        metrics = evaluate_detections(truth, truth, 0.5)
        assert metrics.macro_precision == pytest.approx(1.0)
        assert metrics.macro_recall == pytest.approx(1.0)
        assert metrics.macro_f1 == pytest.approx(1.0)

    def test_all_false_positives(self):
        predictions = [[detection(0, 0, 10, 10)]]
        truths = [[detection(100, 100, 110, 110)]]
        metrics = evaluate_detections(predictions, truths, 0.5)
        assert metrics.per_class["car"].false_positives == 1
        assert metrics.per_class["car"].false_negatives == 1
        assert metrics.macro_precision == 0.0

    def test_missed_detections_count_as_false_negatives(self):
        metrics = evaluate_detections([[]], [[detection(0, 0, 10, 10)]], 0.5)
        assert metrics.per_class["car"].false_negatives == 1
        assert metrics.macro_recall == 0.0

    def test_zero_support_classes_excluded_from_macro_average(self):
        """A class absent from the labels must not drag the average to zero."""
        predictions = [[detection(0, 0, 10, 10, "car"), detection(200, 200, 210, 210, "bus")]]
        truths = [[detection(0, 0, 10, 10, "car")]]
        metrics = evaluate_detections(predictions, truths, 0.5)
        assert metrics.per_class["bus"].support == 0
        assert metrics.macro_recall == pytest.approx(1.0)

    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="mismatch"):
            evaluate_detections([[]], [[], []], 0.5)

    def test_serialises_with_the_threshold_in_the_key(self):
        payload = evaluate_detections([[]], [[]], 0.5).to_dict()
        assert "mAP@0.5" in payload


class TestLaneMetrics:
    def test_resample_returns_nan_outside_the_observed_extent(self):
        import numpy as np

        points = [(100.0, 200.0), (120.0, 300.0)]
        result = resample_lane(points, np.array([100.0, 250.0, 400.0]))
        assert np.isnan(result[0])       # above the lane
        assert not np.isnan(result[1])   # inside
        assert np.isnan(result[2])       # below

    def test_identical_lanes_score_high_iou(self):
        lane = [(100.0, 200.0), (110.0, 300.0), (120.0, 380.0)]
        assert lane_iou(lane, lane, 384) > 0.55

    def test_distant_lanes_score_zero_iou(self):
        a = [(100.0, 200.0), (110.0, 380.0)]
        b = [(500.0, 200.0), (510.0, 380.0)]
        assert lane_iou(a, b, 384) == pytest.approx(0.0)

    def test_tusimple_accuracy_is_one_for_an_exact_match(self):
        lane = [(200.0, 150.0), (210.0, 380.0)]
        assert tusimple_accuracy(lane, lane, 384) == pytest.approx(1.0)

    def test_correct_abstention_is_scored_as_such(self):
        metrics = evaluate_lanes([[]], [[]], 384)
        assert metrics.correct_abstentions == 1
        assert metrics.false_positives == 0

    def test_hallucination_is_counted(self):
        predicted = [[[(100.0, 200.0), (110.0, 380.0)]]]
        metrics = evaluate_lanes(predicted, [[]], 384)
        assert metrics.hallucinations == 1
        assert metrics.false_positives == 1

    def test_missed_lane_counts_as_false_negative(self):
        truth = [[[(100.0, 200.0), (110.0, 380.0)]]]
        metrics = evaluate_lanes([[]], truth, 384)
        assert metrics.false_negatives == 1

    def test_prediction_rate(self):
        predicted = [[[(100.0, 200.0), (110.0, 380.0)]], []]
        truth = [[[(100.0, 200.0), (110.0, 380.0)]], []]
        metrics = evaluate_lanes(predicted, truth, 384)
        assert metrics.prediction_rate == pytest.approx(0.5)


class TestTrackingMetrics:
    @staticmethod
    def _track(track_id: int, x: float) -> Track:
        return Track(
            track_id=track_id,
            class_name="car",
            bbox=BBox(x, 100, x + 50, 160),
            confidence=0.9,
            confirmed=True,
        )

    def test_perfect_tracking(self):
        tracks = [[self._track(1, 100)], [self._track(1, 110)]]
        truth = [[(1, [100, 100, 150, 160], "car")], [(1, [110, 100, 160, 160], "car")]]
        metrics = evaluate_tracking(tracks, truth, 0.5)
        assert metrics.mota == pytest.approx(1.0)
        assert metrics.identity_switches == 0
        assert metrics.idf1() == pytest.approx(1.0)

    def test_detects_an_identity_switch(self):
        tracks = [[self._track(1, 100)], [self._track(2, 110)]]
        truth = [[(1, [100, 100, 150, 160], "car")], [(1, [110, 100, 160, 160], "car")]]
        assert evaluate_tracking(tracks, truth, 0.5).identity_switches == 1

    def test_false_positives_lower_mota(self):
        tracks = [[self._track(1, 100), self._track(2, 400)]]
        truth = [[(1, [100, 100, 150, 160], "car")]]
        assert evaluate_tracking(tracks, truth, 0.5).mota < 1.0

    def test_mota_can_be_negative(self):
        tracks = [[self._track(i, i * 60) for i in range(1, 6)]]
        truth = [[(1, [1000, 1000, 1050, 1060], "car")]]
        assert evaluate_tracking(tracks, truth, 0.5).mota < 0

    def test_unconfirmed_tracks_are_ignored(self):
        track = self._track(1, 100)
        track.confirmed = False
        metrics = evaluate_tracking([[track]], [[(1, [100, 100, 150, 160], "car")]], 0.5)
        assert metrics.false_negatives == 1

    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="mismatch"):
            evaluate_tracking([[]], [[], []], 0.5)


class TestDepthMetrics:
    def test_perfect_metric_prediction(self):
        values = [10.0, 20.0, 30.0]
        metrics = evaluate_depth(values, values, metric_predictions=True, align_scale=False)
        assert metrics.abs_rel == pytest.approx(0.0)
        assert metrics.delta_1 == pytest.approx(1.0)
        assert metrics.scale_aligned is False

    def test_scale_alignment_for_relative_predictions(self):
        """A perfectly-shaped but wrongly-scaled prediction should score well
        after alignment - that is what alignment is for."""
        truth = [10.0, 20.0, 40.0]
        predicted = [1.0, 2.0, 4.0]
        metrics = evaluate_depth(predicted, truth, metric_predictions=False, align_scale=True)
        assert metrics.scale_aligned is True
        assert metrics.scale_factor == pytest.approx(10.0, rel=0.01)
        assert metrics.abs_rel < 0.01

    def test_interpretation_states_the_calibration_status(self):
        payload = evaluate_depth([1.0, 2.0], [10.0, 20.0], metric_predictions=False).to_dict()
        assert "NOT metric" in payload["interpretation"]

    def test_excludes_out_of_range_ground_truth(self):
        metrics = evaluate_depth(
            [10.0, 500.0], [10.0, 500.0], metric_predictions=True, max_depth=80.0
        )
        assert metrics.samples == 1

    def test_empty_input(self):
        assert evaluate_depth([], []).samples == 0

    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="mismatch"):
            evaluate_depth([1.0], [1.0, 2.0])


class TestReport:
    def _context(self, mode: str = "classical") -> RunContext:
        return RunContext(
            dataset="kitti", split="val", mode=mode, device="cpu", samples=100,
            backends={"detection": "classical"}, calibrated=False,
        )

    def test_records_unsupported_sections_with_a_reason(self):
        report = build_report(self._context(), detection={"precision": 0.5})
        assert "lanes" in report["unsupported"]
        assert "kitti" in report["unsupported"]["lanes"]
        assert report["metrics"]["lanes"] is None

    def test_markdown_leads_with_the_disclaimer(self):
        markdown = render_markdown(build_report(self._context()))
        assert markdown.index("Research / Simulation Only") < 200

    def test_markdown_warns_about_classical_backends(self):
        markdown = render_markdown(build_report(self._context("classical")))
        assert "classical" in markdown

    def test_markdown_warns_that_demo_numbers_are_meaningless(self):
        markdown = render_markdown(build_report(self._context("demo")))
        assert "meaningless" in markdown

    def test_markdown_states_the_calibration_status(self):
        markdown = render_markdown(build_report(self._context()))
        assert "depth is relative" in markdown

    def test_markdown_renders_detection_tables(self):
        detection = {
            "precision": 0.8, "recall": 0.7, "f1": 0.75, "mean_iou": 0.6,
            "mAP@0.5": 0.65,
            "per_class": {
                "car": {
                    "support": 10, "precision": 0.8, "recall": 0.7, "f1": 0.75,
                    "average_precision": 0.65, "mean_iou": 0.6,
                }
            },
        }
        markdown = render_markdown(build_report(self._context(), detection=detection))
        assert "| car |" in markdown
        assert "mAP@0.5" in markdown
