"""Detection metrics: precision, recall, F1, IoU and mAP.

Implemented directly rather than pulled from ``pycocotools`` so the core install
stays light and the matching rules are auditable - which matters, because small
differences in how a match is defined move mAP by several points and are the
usual cause of two papers disagreeing about the same model.

Rules used here, matching the COCO convention:

* Predictions are matched to ground truth greedily in descending confidence.
* A ground-truth box may be matched at most once; later predictions on the same
  object are false positives, not duplicates to be ignored.
* Matching is class-aware: a car predicted where a truck exists is both a false
  positive for car and a false negative for truck.
* AP is computed with 101-point interpolation over recall.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ml.detection.nms import iou_matrix
from ml.types import Detection


@dataclass
class ClassMetrics:
    """Per-class detection metrics at a single IoU threshold."""

    class_name: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    average_precision: float = 0.0
    mean_iou: float = 0.0
    support: int = 0

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "support": self.support,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "average_precision": round(self.average_precision, 4),
            "mean_iou": round(self.mean_iou, 4),
        }


@dataclass
class DetectionMetrics:
    """Aggregate detection metrics across all classes."""

    iou_threshold: float = 0.5
    per_class: dict[str, ClassMetrics] = field(default_factory=dict)
    images_evaluated: int = 0

    @property
    def macro_precision(self) -> float:
        return _mean([m.precision for m in self._supported()])

    @property
    def macro_recall(self) -> float:
        return _mean([m.recall for m in self._supported()])

    @property
    def macro_f1(self) -> float:
        return _mean([m.f1 for m in self._supported()])

    @property
    def mean_average_precision(self) -> float:
        return _mean([m.average_precision for m in self._supported()])

    @property
    def mean_iou(self) -> float:
        matched = [m for m in self._supported() if m.true_positives > 0]
        return _mean([m.mean_iou for m in matched])

    def _supported(self) -> list[ClassMetrics]:
        """Only classes present in the ground truth contribute to macro means.

        Including zero-support classes would drag every average toward zero and
        make results depend on the size of the taxonomy rather than performance.
        """
        return [m for m in self.per_class.values() if m.support > 0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "iou_threshold": self.iou_threshold,
            "images_evaluated": self.images_evaluated,
            "precision": round(self.macro_precision, 4),
            "recall": round(self.macro_recall, 4),
            "f1": round(self.macro_f1, 4),
            f"mAP@{self.iou_threshold:g}": round(self.mean_average_precision, 4),
            "mean_iou": round(self.mean_iou, 4),
            "per_class": {name: m.to_dict() for name, m in sorted(self.per_class.items())},
        }


def match_detections(
    predictions: list[Detection],
    ground_truth: list[Detection],
    iou_threshold: float = 0.5,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Greedily match predictions to ground truth within one image and class set.

    Returns ``(matches, unmatched_prediction_indices, unmatched_gt_indices)``
    where each match is ``(prediction_index, gt_index, iou)``.
    """
    if not predictions or not ground_truth:
        return [], list(range(len(predictions))), list(range(len(ground_truth)))

    order = sorted(range(len(predictions)), key=lambda i: predictions[i].confidence, reverse=True)
    pred_boxes = np.array([predictions[i].bbox.to_list() for i in order], dtype=np.float32)
    gt_boxes = np.array([g.bbox.to_list() for g in ground_truth], dtype=np.float32)
    ious = iou_matrix(pred_boxes, gt_boxes)

    matches: list[tuple[int, int, float]] = []
    used_gt: set[int] = set()

    for row, prediction_index in enumerate(order):
        best_iou, best_gt = 0.0, -1
        for gt_index in range(len(ground_truth)):
            if gt_index in used_gt:
                continue
            # Class-aware: never match across classes.
            if predictions[prediction_index].class_name != ground_truth[gt_index].class_name:
                continue
            if ious[row, gt_index] > best_iou:
                best_iou, best_gt = float(ious[row, gt_index]), gt_index

        if best_gt >= 0 and best_iou >= iou_threshold:
            matches.append((prediction_index, best_gt, best_iou))
            used_gt.add(best_gt)

    matched_predictions = {m[0] for m in matches}
    return (
        matches,
        [i for i in range(len(predictions)) if i not in matched_predictions],
        [i for i in range(len(ground_truth)) if i not in used_gt],
    )


def average_precision(
    scores: list[float], is_true_positive: list[bool], total_positives: int
) -> float:
    """101-point interpolated average precision, as used by COCO."""
    if total_positives == 0 or not scores:
        return 0.0

    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    flags = np.asarray(is_true_positive, dtype=bool)[order]

    tp_cumulative = np.cumsum(flags)
    fp_cumulative = np.cumsum(~flags)
    recalls = tp_cumulative / total_positives
    precisions = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1e-9)

    # Make precision monotonically decreasing, then sample at 101 recall points.
    precisions = np.maximum.accumulate(precisions[::-1])[::-1]
    sample_points = np.linspace(0.0, 1.0, 101)
    indices = np.searchsorted(recalls, sample_points, side="left")
    sampled = np.where(indices < len(precisions), precisions[np.clip(indices, 0, len(precisions) - 1)], 0.0)

    return float(np.mean(sampled))


def evaluate_detections(
    predictions_per_image: list[list[Detection]],
    ground_truth_per_image: list[list[Detection]],
    iou_threshold: float = 0.5,
) -> DetectionMetrics:
    """Evaluate a full set of images.

    Both arguments must be aligned by index: entry *i* of each is the prediction
    and ground-truth list for the same image.
    """
    if len(predictions_per_image) != len(ground_truth_per_image):
        raise ValueError(
            f"prediction/ground-truth length mismatch: "
            f"{len(predictions_per_image)} vs {len(ground_truth_per_image)}"
        )

    metrics = DetectionMetrics(
        iou_threshold=iou_threshold, images_evaluated=len(predictions_per_image)
    )
    # Per class: confidence scores, TP flags, IoUs of matches, and GT count.
    scores: dict[str, list[float]] = {}
    flags: dict[str, list[bool]] = {}
    ious: dict[str, list[float]] = {}

    for predictions, truths in zip(predictions_per_image, ground_truth_per_image, strict=True):
        for truth in truths:
            entry = metrics.per_class.setdefault(
                truth.class_name, ClassMetrics(truth.class_name)
            )
            entry.support += 1

        matches, unmatched_predictions, unmatched_truths = match_detections(
            predictions, truths, iou_threshold
        )

        for prediction_index, _, iou in matches:
            name = predictions[prediction_index].class_name
            entry = metrics.per_class.setdefault(name, ClassMetrics(name))
            entry.true_positives += 1
            scores.setdefault(name, []).append(predictions[prediction_index].confidence)
            flags.setdefault(name, []).append(True)
            ious.setdefault(name, []).append(iou)

        for prediction_index in unmatched_predictions:
            name = predictions[prediction_index].class_name
            entry = metrics.per_class.setdefault(name, ClassMetrics(name))
            entry.false_positives += 1
            scores.setdefault(name, []).append(predictions[prediction_index].confidence)
            flags.setdefault(name, []).append(False)

        for gt_index in unmatched_truths:
            name = truths[gt_index].class_name
            metrics.per_class.setdefault(name, ClassMetrics(name)).false_negatives += 1

    for name, entry in metrics.per_class.items():
        entry.average_precision = average_precision(
            scores.get(name, []), flags.get(name, []), entry.support
        )
        entry.mean_iou = _mean(ious.get(name, []))

    return metrics


def evaluate_at_thresholds(
    predictions_per_image: list[list[Detection]],
    ground_truth_per_image: list[list[Detection]],
    thresholds: tuple[float, ...] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
) -> dict[str, Any]:
    """Evaluate across IoU thresholds and report COCO-style mAP@[.5:.95]."""
    results = {
        f"{threshold:g}": evaluate_detections(
            predictions_per_image, ground_truth_per_image, threshold
        )
        for threshold in thresholds
    }
    return {
        "mAP@0.5": round(results["0.5"].mean_average_precision, 4) if "0.5" in results else None,
        "mAP@0.75": round(results["0.75"].mean_average_precision, 4) if "0.75" in results else None,
        "mAP@[.5:.95]": round(
            _mean([m.mean_average_precision for m in results.values()]), 4
        ),
        "by_threshold": {key: value.to_dict() for key, value in results.items()},
    }


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0
