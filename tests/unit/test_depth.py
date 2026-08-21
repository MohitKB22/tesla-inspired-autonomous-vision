"""Unit tests for monocular depth estimation.

The most important assertions here are about *labelling*: an uncalibrated
estimate must never claim to be metric, and an unavailable distance must be
``None`` rather than zero.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml.depth.geometric import (
    DEFAULT_CLASS_HEIGHTS_M,
    DepthConfig,
    GeometricDepthEstimator,
    NullDepthEstimator,
)
from ml.types import BBox, Detection


class TestDepthConfig:
    def test_uncalibrated_by_default(self):
        assert DepthConfig().is_calibrated is False

    def test_calibrated_when_focal_supplied(self):
        assert DepthConfig(camera_focal_px=700.0).is_calibrated is True

    def test_derives_focal_from_assumed_fov_when_uncalibrated(self):
        config = DepthConfig(assumed_hfov_deg=60.0)
        focal = config.focal_for_width(640)
        # 320 / tan(30 degrees)
        assert focal == pytest.approx(554.26, abs=0.5)

    def test_uses_configured_focal_when_present(self):
        assert DepthConfig(camera_focal_px=800.0).focal_for_width(640) == 800.0

    def test_rejects_invalid_values(self):
        with pytest.raises(ValueError, match="camera_focal_px"):
            DepthConfig(camera_focal_px=-1)
        with pytest.raises(ValueError, match="camera_height_m"):
            DepthConfig(camera_height_m=0)
        with pytest.raises(ValueError, match="smoothing"):
            DepthConfig(smoothing=1.0)
        with pytest.raises(ValueError, match="horizon_ratio"):
            DepthConfig(horizon_ratio=0.0)


class TestGeometricDepth:
    def test_larger_boxes_are_estimated_closer(self, blank_frame):
        estimator = GeometricDepthEstimator(DepthConfig(smoothing=0.0))
        near = Detection(BBox(300, 200, 400, 340), 0.9, "car")
        far = Detection(BBox(320, 195, 350, 225), 0.9, "car")
        results = estimator.estimate(blank_frame, [near, far])
        assert results[0].distance_m < results[1].distance_m

    def test_uncalibrated_output_is_flagged_non_metric(self, blank_frame):
        estimator = GeometricDepthEstimator(DepthConfig())
        result = estimator.estimate(
            blank_frame, [Detection(BBox(300, 220, 380, 300), 0.9, "car")]
        )[0]
        assert result.metric is False
        assert "uncalibrated" in result.method

    def test_calibrated_output_is_flagged_metric(self, blank_frame):
        estimator = GeometricDepthEstimator(DepthConfig(camera_focal_px=700.0))
        result = estimator.estimate(
            blank_frame, [Detection(BBox(300, 220, 380, 300), 0.9, "car")]
        )[0]
        assert result.metric is True
        assert "uncalibrated" not in result.method

    def test_calibrated_height_relation_is_arithmetically_correct(self, blank_frame):
        """Z = f*H/h. With f=700, H=1.5, h=100 -> 10.5 m."""
        config = DepthConfig(camera_focal_px=700.0, smoothing=0.0)
        estimator = GeometricDepthEstimator(config)
        # Place the box high enough that the ground-plane relation is skipped,
        # isolating the height relation.
        detection = Detection(BBox(300, 60, 380, 160), 0.9, "car")
        result = estimator.estimate_one(detection, 700.0, 1000.0, 640, 384)
        assert result.distance_m == pytest.approx(10.5, rel=0.01)

    def test_unknown_class_yields_none_not_zero(self, blank_frame):
        estimator = GeometricDepthEstimator()
        result = estimator.estimate(
            blank_frame, [Detection(BBox(10, 10, 90, 90), 0.9, "spaceship")]
        )[0]
        assert result.distance_m is None
        assert result.method == "insufficient-geometry"

    def test_degenerate_box_yields_none(self, blank_frame):
        estimator = GeometricDepthEstimator()
        result = estimator.estimate(
            blank_frame, [Detection(BBox(10, 10, 90, 11), 0.9, "car")]
        )[0]
        assert result.distance_m is None

    def test_quality_is_capped_when_uncalibrated(self, blank_frame):
        estimator = GeometricDepthEstimator(DepthConfig())
        detection = Detection(BBox(200, 150, 440, 380), 1.0, "car")
        assert estimator.estimate(blank_frame, [detection])[0].quality <= 0.6

    def test_truncated_boxes_are_penalised(self, blank_frame):
        estimator = GeometricDepthEstimator(DepthConfig(smoothing=0.0))
        interior = Detection(BBox(200, 200, 300, 300), 0.9, "car")
        truncated = Detection(BBox(0, 200, 100, 300), 0.9, "car")
        results = estimator.estimate(blank_frame, [interior, truncated])
        assert results[1].quality < results[0].quality

    def test_smoothing_damps_a_sudden_jump(self, blank_frame):
        estimator = GeometricDepthEstimator(DepthConfig(smoothing=0.8))
        stable = Detection(BBox(300, 200, 380, 300), 0.9, "car")
        first = estimator.estimate(blank_frame, [stable])[0]
        jumped = Detection(BBox(300, 200, 380, 220), 0.9, "car")
        second = estimator.estimate(blank_frame, [jumped])[0]
        assert second.raw_distance_m is not None
        # The smoothed value must lag the raw jump.
        assert abs(second.distance_m - first.distance_m) < abs(
            second.raw_distance_m - first.distance_m
        )

    def test_reset_clears_smoothing_state(self, blank_frame):
        estimator = GeometricDepthEstimator(DepthConfig(smoothing=0.8))
        detection = Detection(BBox(300, 200, 380, 300), 0.9, "car")
        estimator.estimate(blank_frame, [detection])
        estimator.reset()
        assert estimator._smoothed == {}

    def test_distances_are_clamped_to_configured_range(self, blank_frame):
        config = DepthConfig(max_distance_m=50.0, smoothing=0.0)
        estimator = GeometricDepthEstimator(config)
        tiny = Detection(BBox(320, 180, 323, 183), 0.9, "car")
        result = estimator.estimate(blank_frame, [tiny])[0]
        assert result.distance_m <= 50.0

    def test_empty_detection_list(self, blank_frame):
        assert GeometricDepthEstimator().estimate(blank_frame, []) == []

    def test_empty_frame_reports_disabled(self):
        estimator = GeometricDepthEstimator()
        results = estimator.estimate(
            np.zeros((0, 0, 3), dtype=np.uint8),
            [Detection(BBox(0, 0, 10, 10), 0.9, "car")],
        )
        assert results[0].distance_m is None

    def test_info_warns_loudly_when_uncalibrated(self):
        info = GeometricDepthEstimator(DepthConfig()).info
        assert any("NO CAMERA CALIBRATION" in item for item in info.limitations)

    def test_all_supported_classes_have_a_height_prior(self):
        from ml import SUPPORTED_CLASSES

        assert set(SUPPORTED_CLASSES) <= set(DEFAULT_CLASS_HEIGHTS_M)


class TestNullDepthEstimator:
    def test_reports_none_not_zero(self, blank_frame, sample_detections):
        results = NullDepthEstimator().estimate(blank_frame, sample_detections)
        assert len(results) == len(sample_detections)
        assert all(r.distance_m is None for r in results)
        assert all(r.method == "disabled" for r in results)

    def test_is_always_available(self):
        assert NullDepthEstimator().info.available is True
