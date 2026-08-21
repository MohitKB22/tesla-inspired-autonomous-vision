"""Unit tests for configuration handling and detector post-processing."""

from __future__ import annotations

import numpy as np
import pytest
from app.config import Settings, _deep_merge

from inference.config import build_pipeline_config
from ml.detection import DemoDetector, DetectionConfig, build_detector
from ml.detection.classical import ClassicalDetector
from ml.types import BBox, Detection, InferenceMode


class TestDeepMerge:
    def test_merges_nested_mappings(self):
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"y": 20, "z": 30}}
        assert _deep_merge(base, override) == {"a": {"x": 1, "y": 20, "z": 30}, "b": 3}

    def test_none_values_do_not_erase_base_values(self):
        """An unset environment variable must not blank out a YAML setting."""
        assert _deep_merge({"a": 1}, {"a": None}) == {"a": 1}

    def test_scalar_overrides_replace(self):
        assert _deep_merge({"a": {"x": 1}}, {"a": 5}) == {"a": 5}

    def test_does_not_mutate_the_base(self):
        base = {"a": {"x": 1}}
        _deep_merge(base, {"a": {"x": 2}})
        assert base == {"a": {"x": 1}}


class TestSettings:
    def test_defaults_are_safe(self):
        settings = Settings()
        assert settings.inference_mode == "classical"
        assert settings.device == "cpu"
        assert settings.camera_focal_px is None    # uncalibrated by default

    def test_blank_focal_length_is_none_not_zero(self):
        assert Settings(camera_focal_px="").camera_focal_px is None
        assert Settings(camera_focal_px="null").camera_focal_px is None

    def test_rejects_out_of_range_thresholds(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            Settings(conf_threshold=1.5)

    def test_rejects_tiny_resolution(self):
        with pytest.raises(ValueError, match="at least 32"):
            Settings(input_width=8)

    def test_parses_comma_separated_lists(self):
        settings = Settings(cors_origins="http://a.test, http://b.test")
        assert settings.cors_origin_list == ["http://a.test", "http://b.test"]
        assert Settings(class_filter="car, truck").class_filter_tuple == ("car", "truck")

    def test_extension_sets_are_lowercased(self):
        settings = Settings(allowed_video_ext=".MP4,.AVI")
        assert settings.video_extensions == {".mp4", ".avi"}

    def test_redacted_dict_hides_sensitive_keys(self):
        data = Settings().redacted_dict()
        assert data["disclaimer"].startswith("Research / Simulation Only")
        assert data["calibrated"] is False
        for key, value in data.items():
            if any(marker in key.lower() for marker in ("secret", "token", "password")):
                assert value == "***redacted***"

    def test_pipeline_settings_merge_produces_a_valid_config(self):
        config = build_pipeline_config(Settings().pipeline_settings())
        assert config.mode is InferenceMode.CLASSICAL
        assert config.detection.conf_threshold > 0

    def test_environment_overrides_yaml(self):
        settings = Settings(conf_threshold=0.77, inference_mode="demo")
        config = build_pipeline_config(settings.pipeline_settings())
        assert config.detection.conf_threshold == pytest.approx(0.77)
        assert config.mode is InferenceMode.DEMO


class TestDetectionConfig:
    def test_rejects_invalid_thresholds(self):
        with pytest.raises(ValueError, match="conf_threshold"):
            DetectionConfig(conf_threshold=1.5)
        with pytest.raises(ValueError, match="iou_threshold"):
            DetectionConfig(iou_threshold=-0.1)
        with pytest.raises(ValueError, match="max_detections"):
            DetectionConfig(max_detections=0)
        with pytest.raises(ValueError, match="at least 32"):
            DetectionConfig(input_width=16)

    def test_rejects_unknown_class_in_filter(self):
        with pytest.raises(ValueError, match="unknown classes"):
            DetectionConfig(class_filter=("spaceship",))

    def test_empty_filter_means_all_classes(self):
        config = DetectionConfig()
        assert config.active_classes == config.classes
        assert config.accepts("car")

    def test_filter_restricts_accepted_classes(self):
        config = DetectionConfig(class_filter=("car",))
        assert config.accepts("car")
        assert not config.accepts("pedestrian")


class TestPostprocess:
    def test_drops_low_confidence_detections(self, blank_frame):
        detector = DemoDetector(DetectionConfig(conf_threshold=0.5))
        raw = [
            Detection(BBox(10, 10, 60, 60), 0.9, "car"),
            Detection(BBox(200, 10, 260, 60), 0.2, "car"),
        ]
        kept = detector.postprocess(raw, 640, 384)
        assert len(kept) == 1

    def test_applies_the_class_filter(self, blank_frame):
        detector = DemoDetector(DetectionConfig(class_filter=("car",), conf_threshold=0.1))
        raw = [
            Detection(BBox(10, 10, 60, 60), 0.9, "car"),
            Detection(BBox(200, 10, 260, 60), 0.9, "pedestrian"),
        ]
        kept = detector.postprocess(raw, 640, 384)
        assert [d.class_name for d in kept] == ["car"]

    def test_caps_the_detection_count(self):
        detector = DemoDetector(DetectionConfig(max_detections=3, conf_threshold=0.1))
        raw = [Detection(BBox(i * 30, 10, i * 30 + 20, 60), 0.9, "car") for i in range(20)]
        assert len(detector.postprocess(raw, 640, 384)) <= 3

    def test_assigns_frame_id_and_timestamp(self):
        detector = DemoDetector(DetectionConfig(conf_threshold=0.1))
        kept = detector.postprocess(
            [Detection(BBox(10, 10, 60, 60), 0.9, "car")], 640, 384, frame_id=42, timestamp=1.4
        )
        assert kept[0].frame_id == 42
        assert kept[0].timestamp == pytest.approx(1.4)

    def test_assigns_class_ids(self):
        detector = DemoDetector(DetectionConfig(conf_threshold=0.1))
        kept = detector.postprocess([Detection(BBox(10, 10, 60, 60), 0.9, "car")], 640, 384)
        assert kept[0].class_id == detector.config.classes.index("car")


class TestDemoDetector:
    def test_is_deterministic(self, blank_frame):
        first = DemoDetector().detect(blank_frame, 42, 1.4)
        second = DemoDetector().detect(blank_frame, 42, 1.4)
        assert [d.to_dict() for d in first] == [d.to_dict() for d in second]

    def test_flags_every_detection_as_demo(self, blank_frame):
        for detection in DemoDetector().detect(blank_frame, 10, 0.4):
            assert detection.attributes.get("demo") is True

    def test_reports_its_synthetic_nature(self):
        info = DemoDetector().info
        assert info.backend == "demo"
        assert any("Synthetic" in item for item in info.limitations)

    def test_empty_frame_returns_nothing(self):
        assert DemoDetector().detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []

    def test_boxes_stay_inside_the_frame(self, blank_frame):
        for detection in DemoDetector().detect(blank_frame, 30, 1.2):
            assert 0 <= detection.bbox.x1 <= 640
            assert 0 <= detection.bbox.y2 <= 384


class TestClassicalDetector:
    def test_reports_its_limitations_honestly(self):
        info = ClassicalDetector().info
        assert info.available
        assert len(info.limitations) >= 4
        assert any("lower accuracy" in item for item in info.limitations)

    def test_runs_on_a_road_scene(self, road_frame):
        detections = ClassicalDetector().detect(road_frame, 0, 0.0)
        assert all(0 <= d.confidence <= 1 for d in detections)

    def test_empty_frame_returns_nothing(self):
        assert ClassicalDetector().detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []

    def test_grayscale_input_is_accepted(self):
        gray = np.full((384, 640), 90, dtype=np.uint8)
        assert isinstance(ClassicalDetector().detect(gray, 0, 0.0), list)

    def test_reset_restarts_the_background_model(self, road_frame):
        detector = ClassicalDetector()
        for index in range(5):
            detector.detect(road_frame, index, index / 30)
        detector.reset()
        assert detector._frames_seen == 0

    def test_confidence_never_reaches_certainty(self, road_frame):
        """A geometry-based classifier must not claim 99% confidence."""
        detector = ClassicalDetector()
        for index in range(20):
            detections = detector.detect(road_frame, index, index / 30)
        assert all(d.confidence <= 0.9 for d in detections)


class TestBuildDetector:
    def test_demo_mode(self):
        assert isinstance(build_detector(InferenceMode.DEMO), DemoDetector)

    def test_classical_mode(self):
        assert isinstance(build_detector(InferenceMode.CLASSICAL), ClassicalDetector)

    def test_real_mode_degrades_when_weights_are_missing(self):
        """Without the ml extras, `real` must fall back and say so."""
        detector = build_detector(
            InferenceMode.REAL,
            DetectionConfig(weights_path="/nonexistent/model.pt"),
            strict=False,
        )
        assert isinstance(detector, ClassicalDetector)
        degraded_from, reason = detector.degradation
        assert degraded_from == "real"
        assert reason
        assert detector.info.degraded_from == "real"

    def test_strict_mode_raises_instead_of_degrading(self):
        from ml.base import ModelUnavailableError

        with pytest.raises(ModelUnavailableError):
            build_detector(
                InferenceMode.REAL,
                DetectionConfig(weights_path="/nonexistent/model.pt"),
                strict=True,
            )

    def test_accepts_a_string_mode(self):
        assert isinstance(build_detector("demo"), DemoDetector)
