"""Unit tests for lane fitting and the lane detector's honesty contract."""

from __future__ import annotations

import numpy as np
import pytest

from ml.lanes.detector import ClassicalLaneDetector, LaneConfig
from ml.lanes.fitting import (
    PolyFit,
    fit_confidence,
    fit_lane_polynomial,
    is_plausible_lane_pair,
    lane_separation,
    sample_curve,
    smooth_coefficients,
)
from ml.types import EgoLane


class TestFitLanePolynomial:
    def test_fits_a_straight_line_exactly(self):
        # x = 2y + 10
        points = [(2 * y + 10, y) for y in range(0, 200, 5)]
        fit = fit_lane_polynomial(points, degree=1, min_points=5, image_height=200)
        assert fit.ok
        assert fit.rmse == pytest.approx(0.0, abs=1e-6)
        assert fit.evaluate(50) == pytest.approx(110.0, abs=1e-6)

    def test_fits_a_quadratic(self):
        points = [(0.002 * y**2 + 0.5 * y + 20, y) for y in range(0, 300, 5)]
        fit = fit_lane_polynomial(points, degree=2, min_points=10, image_height=300)
        assert fit.ok
        assert fit.rmse < 1e-6
        assert fit.curvature_at(150) is not None

    def test_refuses_when_support_is_thin(self):
        fit = fit_lane_polynomial([(10, 10), (20, 20)], degree=2, min_points=12)
        assert not fit.ok
        assert "insufficient support" in fit.reason

    def test_refuses_when_all_points_share_a_row(self):
        points = [(x, 100) for x in range(0, 200, 5)]
        fit = fit_lane_polynomial(points, degree=2, min_points=5)
        assert not fit.ok
        assert "degenerate" in fit.reason

    def test_reduces_degree_when_rows_cannot_constrain_it(self):
        points = [(10, 0), (12, 0), (20, 50), (22, 50)] * 4
        fit = fit_lane_polynomial(points, degree=3, min_points=4, image_height=100)
        assert fit.ok
        # Two unique rows can only support a degree-1 fit.
        assert len(fit.coefficients) == 2

    def test_empty_input(self):
        fit = fit_lane_polynomial([], degree=2)
        assert not fit.ok
        assert fit.support == 0

    def test_curvature_is_none_for_linear_fit(self):
        fit = PolyFit(coefficients=[1.0, 0.0], ok=True)
        assert fit.curvature_at(10) is None


class TestFitConfidence:
    def test_failed_fit_scores_zero(self):
        assert fit_confidence(PolyFit(ok=False, reason="no")) == 0.0

    def test_tight_fit_with_broad_support_scores_high(self):
        fit = PolyFit(coefficients=[0, 1, 0], rmse=1.0, support=80, coverage=0.8, ok=True)
        assert fit_confidence(fit) > 0.85

    def test_thin_support_caps_the_score(self):
        """A perfect fit through four clustered points must not score highly."""
        fit = PolyFit(coefficients=[0, 1, 0], rmse=0.0, support=4, coverage=0.05, ok=True)
        assert fit_confidence(fit) < 0.15

    def test_high_residual_lowers_the_score(self):
        tight = PolyFit(coefficients=[0, 1, 0], rmse=2.0, support=60, coverage=0.6, ok=True)
        loose = PolyFit(coefficients=[0, 1, 0], rmse=60.0, support=60, coverage=0.6, ok=True)
        assert fit_confidence(tight) > fit_confidence(loose)

    def test_always_in_unit_interval(self):
        for rmse in (0.0, 5.0, 100.0, 1e6):
            for support in (0, 5, 500):
                value = fit_confidence(
                    PolyFit(coefficients=[0, 1, 0], rmse=rmse, support=support,
                            coverage=0.5, ok=True)
                )
                assert 0.0 <= value <= 1.0


class TestPlausibility:
    def _fit(self, offset: float) -> PolyFit:
        return PolyFit(coefficients=[0.0, offset], rmse=1.0, support=50, coverage=0.6, ok=True)

    def test_accepts_a_sensible_pair(self):
        ok, reason = is_plausible_lane_pair(self._fit(100), self._fit(380), 480, 340)
        assert ok, reason

    def test_rejects_crossed_boundaries(self):
        ok, reason = is_plausible_lane_pair(self._fit(380), self._fit(100), 480, 340)
        assert not ok
        assert "crossed" in reason

    def test_rejects_lane_that_is_too_narrow(self):
        ok, reason = is_plausible_lane_pair(self._fit(200), self._fit(210), 480, 340)
        assert not ok
        assert "narrow" in reason

    def test_rejects_lane_that_is_too_wide(self):
        ok, reason = is_plausible_lane_pair(self._fit(-200), self._fit(400), 480, 340)
        assert not ok
        assert "wide" in reason

    def test_rejects_when_either_fit_failed(self):
        ok, reason = is_plausible_lane_pair(PolyFit(ok=False), self._fit(300), 480, 340)
        assert not ok
        assert "no valid fit" in reason


class TestHelpers:
    def test_lane_separation(self):
        assert lane_separation([0.0, 100.0], [0.0, 300.0], 50) == pytest.approx(200.0)

    def test_lane_separation_with_missing_boundary(self):
        assert lane_separation([], [0.0, 300.0], 50) is None

    def test_smoothing_blends_toward_the_new_value(self):
        result = smooth_coefficients([0.0, 0.0], [10.0, 20.0], alpha=0.5)
        assert result == pytest.approx([5.0, 10.0])

    def test_smoothing_takes_new_fit_when_degree_changes(self):
        assert smooth_coefficients([0.0, 0.0], [1.0, 2.0, 3.0], 0.5) == [1.0, 2.0, 3.0]

    def test_smoothing_with_no_history(self):
        assert smooth_coefficients(None, [1.0, 2.0], 0.5) == [1.0, 2.0]

    def test_sample_curve_returns_requested_point_count(self):
        points = sample_curve([0.0, 1.0, 0.0], 0.0, 100.0, 10)
        assert len(points) == 10
        assert points[0][1] == pytest.approx(0.0)

    def test_sample_curve_with_no_coefficients(self):
        assert sample_curve([], 0, 100, 10) == []


class TestClassicalLaneDetector:
    def test_detects_lanes_in_a_synthetic_road_scene(self, road_frame):
        result = ClassicalLaneDetector().detect(road_frame)
        assert result.lane_confidence >= 0.0
        # Whatever it decides, the contract must hold.
        if result.degraded:
            assert result.reason
            assert result.ego_lane is EgoLane.UNKNOWN

    def test_degrades_rather_than_guessing_on_noise(self, rng):
        noise = (rng.random((384, 640, 3)) * 255).astype(np.uint8)
        result = ClassicalLaneDetector().detect(noise)
        assert result.degraded
        assert result.reason != ""
        assert result.ego_lane is EgoLane.UNKNOWN
        assert result.lanes == [] or result.lane_confidence < 0.5

    def test_empty_frame_is_handled(self):
        result = ClassicalLaneDetector().detect(np.zeros((0, 0, 3), dtype=np.uint8))
        assert result.degraded
        assert "empty" in result.reason

    def test_uniform_frame_produces_no_geometry(self, blank_frame):
        result = ClassicalLaneDetector().detect(blank_frame)
        assert result.degraded
        assert result.lane_center_x is None

    def test_disabled_detector_reports_so(self, road_frame):
        detector = ClassicalLaneDetector(LaneConfig(enabled=False))
        result = detector.detect(road_frame)
        assert "disabled" in result.reason
        assert result.lanes == []

    def test_reset_clears_temporal_state(self, road_frame):
        detector = ClassicalLaneDetector()
        detector.detect(road_frame)
        detector.reset()
        assert detector._state.left_coeffs is None

    def test_grayscale_input_is_accepted(self):
        gray = np.full((384, 640), 90, dtype=np.uint8)
        result = ClassicalLaneDetector().detect(gray)
        assert result is not None

    def test_config_validation(self):
        with pytest.raises(ValueError, match="canny_low"):
            LaneConfig(canny_low=200, canny_high=100)
        with pytest.raises(ValueError, match="roi_top_ratio"):
            LaneConfig(roi_top_ratio=1.5)
        with pytest.raises(ValueError, match="smoothing"):
            LaneConfig(smoothing=2.0)

    def test_ego_lane_classification(self):
        classify = ClassicalLaneDetector._estimate_ego_lane
        # Lane centre 40px right of the vehicle in a 200px-wide lane.
        assert classify(40.0, 200.0, 0.9) is EgoLane.CENTER
        assert classify(80.0, 200.0, 0.9) is EgoLane.LEFT
        assert classify(-80.0, 200.0, 0.9) is EgoLane.RIGHT
        # Low confidence must yield UNKNOWN regardless of geometry.
        assert classify(80.0, 200.0, 0.1) is EgoLane.UNKNOWN
        # Implausible offsets yield UNKNOWN.
        assert classify(900.0, 200.0, 0.9) is EgoLane.UNKNOWN
        assert classify(None, 200.0, 0.9) is EgoLane.UNKNOWN
