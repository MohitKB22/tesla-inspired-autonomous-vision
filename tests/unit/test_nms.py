"""Unit tests for NMS, IoU and box utilities."""

from __future__ import annotations

import numpy as np
import pytest

from ml.detection.nms import (
    class_aware_nms,
    clip_detections,
    iou_matrix,
    letterbox,
    merge_duplicates,
    nms,
    unletterbox_bbox,
)
from ml.types import BBox, Detection


class TestIouMatrix:
    def test_identical_boxes_have_iou_one(self):
        boxes = np.array([[0, 0, 10, 10]], dtype=np.float32)
        assert iou_matrix(boxes, boxes)[0, 0] == pytest.approx(1.0)

    def test_disjoint_boxes_have_iou_zero(self):
        a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        b = np.array([[50, 50, 60, 60]], dtype=np.float32)
        assert iou_matrix(a, b)[0, 0] == pytest.approx(0.0)

    def test_half_overlap(self):
        a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        b = np.array([[5, 0, 15, 10]], dtype=np.float32)
        # intersection 50, union 150
        assert iou_matrix(a, b)[0, 0] == pytest.approx(1 / 3, abs=1e-5)

    def test_empty_inputs_return_correctly_shaped_matrix(self):
        empty = np.empty((0, 4), dtype=np.float32)
        boxes = np.array([[0, 0, 5, 5]], dtype=np.float32)
        assert iou_matrix(empty, boxes).shape == (0, 1)
        assert iou_matrix(boxes, empty).shape == (1, 0)
        assert iou_matrix(empty, empty).shape == (0, 0)

    def test_zero_area_box_does_not_produce_nan(self):
        degenerate = np.array([[5, 5, 5, 5]], dtype=np.float32)
        other = np.array([[0, 0, 10, 10]], dtype=np.float32)
        result = iou_matrix(degenerate, other)
        assert np.isfinite(result).all()
        assert result[0, 0] == pytest.approx(0.0)


class TestNms:
    def test_suppresses_overlapping_lower_scoring_box(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        assert nms(boxes, scores, iou_threshold=0.5) == [0]

    def test_keeps_distinct_boxes(self):
        boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        assert sorted(nms(boxes, scores, iou_threshold=0.5)) == [0, 1]

    def test_returns_indices_in_descending_score_order(self):
        boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [90, 90, 99, 99]], dtype=np.float32)
        scores = np.array([0.3, 0.9, 0.6], dtype=np.float32)
        assert nms(boxes, scores, 0.5) == [1, 2, 0]

    def test_respects_max_detections(self):
        boxes = np.array([[i * 20, 0, i * 20 + 10, 10] for i in range(5)], dtype=np.float32)
        scores = np.linspace(0.5, 0.9, 5).astype(np.float32)
        assert len(nms(boxes, scores, 0.5, max_detections=2)) == 2

    def test_empty_input(self):
        assert nms(np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)) == []

    def test_rejects_invalid_threshold(self):
        boxes = np.array([[0, 0, 1, 1]], dtype=np.float32)
        with pytest.raises(ValueError, match="iou_threshold"):
            nms(boxes, np.array([1.0], dtype=np.float32), iou_threshold=1.5)

    def test_rejects_length_mismatch(self):
        boxes = np.array([[0, 0, 1, 1], [2, 2, 3, 3]], dtype=np.float32)
        with pytest.raises(ValueError, match="same length"):
            nms(boxes, np.array([1.0], dtype=np.float32))


class TestClassAwareNms:
    def test_does_not_suppress_across_classes(self):
        """A pedestrian overlapping a car must survive - this is the whole point."""
        detections = [
            Detection(BBox(0, 0, 10, 10), 0.9, "car"),
            Detection(BBox(1, 1, 11, 11), 0.8, "pedestrian"),
        ]
        assert len(class_aware_nms(detections, 0.3)) == 2

    def test_suppresses_within_a_class(self):
        detections = [
            Detection(BBox(0, 0, 10, 10), 0.9, "car"),
            Detection(BBox(1, 1, 11, 11), 0.8, "car"),
        ]
        kept = class_aware_nms(detections, 0.3)
        assert len(kept) == 1
        assert kept[0].confidence == pytest.approx(0.9)

    def test_output_sorted_by_confidence(self):
        detections = [
            Detection(BBox(0, 0, 10, 10), 0.4, "car"),
            Detection(BBox(50, 50, 60, 60), 0.95, "truck"),
            Detection(BBox(100, 100, 110, 110), 0.7, "bus"),
        ]
        kept = class_aware_nms(detections, 0.5)
        assert [d.confidence for d in kept] == sorted(
            [d.confidence for d in kept], reverse=True
        )

    def test_empty_input(self):
        assert class_aware_nms([], 0.5) == []


class TestMergeDuplicates:
    def test_drops_nested_box_of_same_class(self):
        detections = [
            Detection(BBox(0, 0, 100, 100), 0.9, "car"),
            Detection(BBox(10, 10, 90, 90), 0.5, "car"),  # ~64% contained
        ]
        assert len(merge_duplicates(detections, containment_threshold=0.6)) == 1

    def test_keeps_nested_box_of_different_class(self):
        detections = [
            Detection(BBox(0, 0, 100, 100), 0.9, "truck"),
            Detection(BBox(10, 10, 90, 90), 0.5, "pedestrian"),
        ]
        assert len(merge_duplicates(detections, containment_threshold=0.6)) == 2

    def test_single_detection_passes_through(self):
        detections = [Detection(BBox(0, 0, 10, 10), 0.9, "car")]
        assert len(merge_duplicates(detections)) == 1


class TestClipDetections:
    def test_clamps_to_frame(self):
        detections = [Detection(BBox(-20, -20, 700, 500), 0.9, "car")]
        clipped = clip_detections(detections, 640, 384)
        assert clipped[0].bbox.to_list() == [0.0, 0.0, 640.0, 384.0]

    def test_drops_fully_offscreen_boxes(self):
        detections = [Detection(BBox(700, 500, 800, 600), 0.9, "car")]
        assert clip_detections(detections, 640, 384) == []


class TestLetterbox:
    def test_preserves_aspect_ratio(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        result, scale, (pad_x, pad_y) = letterbox(image, 640, 640)
        assert result.shape[:2] == (640, 640)
        assert scale == pytest.approx(3.2)
        assert pad_y > 0 and pad_x == 0

    def test_roundtrip_recovers_original_coordinates(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        _, scale, pad = letterbox(image, 640, 640)
        original = BBox(20, 30, 60, 70)
        transformed = BBox(
            original.x1 * scale + pad[0],
            original.y1 * scale + pad[1],
            original.x2 * scale + pad[0],
            original.y2 * scale + pad[1],
        )
        recovered = unletterbox_bbox(transformed, scale, pad)
        assert recovered.to_list() == pytest.approx(original.to_list(), abs=1e-4)

    def test_grayscale_input(self):
        image = np.zeros((50, 80), dtype=np.uint8)
        result, _, _ = letterbox(image, 128, 128)
        assert result.shape == (128, 128)

    def test_rejects_empty_image(self):
        with pytest.raises(ValueError, match="empty"):
            letterbox(np.zeros((0, 0, 3), dtype=np.uint8), 64, 64)
