"""Lane detection metrics.

Two complementary measures:

**CULane-style F1** - a predicted lane matches a ground-truth lane when their
IoU, computed over lines drawn at a fixed width (30 px at 1640x590 in the
original benchmark, scaled here), exceeds 0.5. This is the standard number
quoted in the lane-detection literature.

**TuSimple-style accuracy** - the fraction of sampled image rows where the
predicted x is within 20 px of the ground-truth x. This is more forgiving and
more diagnostic: it tells you *how far off* a boundary is, not just whether it
counted.

Both are reported, because a system can score well on one and poorly on the
other, and quoting only the flattering number is how lane results get oversold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class LaneMetrics:
    """Aggregate lane metrics."""

    frames_evaluated: int = 0
    frames_with_prediction: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    accuracy_samples: list[float] = field(default_factory=list)
    #: Frames where the detector correctly declined to predict.
    correct_abstentions: int = 0
    #: Frames where it predicted geometry that matched nothing.
    hallucinations: int = 0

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

    @property
    def accuracy(self) -> float:
        return float(np.mean(self.accuracy_samples)) if self.accuracy_samples else 0.0

    @property
    def prediction_rate(self) -> float:
        return (
            self.frames_with_prediction / self.frames_evaluated
            if self.frames_evaluated
            else 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames_evaluated": self.frames_evaluated,
            "frames_with_prediction": self.frames_with_prediction,
            "prediction_rate": round(self.prediction_rate, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "accuracy": round(self.accuracy, 4),
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "correct_abstentions": self.correct_abstentions,
            "hallucinations": self.hallucinations,
        }


def resample_lane(
    points: list[tuple[float, float]], rows: np.ndarray
) -> np.ndarray:
    """Interpolate a lane's x position at the given image rows.

    Rows outside the lane's own vertical extent yield ``NaN`` rather than an
    extrapolated value - extrapolating a lane beyond where it was observed is
    exactly the kind of fabrication this platform avoids.
    """
    if len(points) < 2:
        return np.full(rows.shape, np.nan)

    ordered = sorted(points, key=lambda p: p[1])
    ys = np.array([p[1] for p in ordered], dtype=np.float64)
    xs = np.array([p[0] for p in ordered], dtype=np.float64)

    result = np.interp(rows, ys, xs, left=np.nan, right=np.nan)
    result[(rows < ys.min()) | (rows > ys.max())] = np.nan
    return result


def lane_iou(
    predicted: list[tuple[float, float]],
    truth: list[tuple[float, float]],
    image_height: int,
    line_width_px: float = 30.0,
    num_rows: int = 60,
) -> float:
    """IoU between two lanes drawn as fixed-width lines.

    Approximated row-wise: at each sampled row both lanes occupy a horizontal
    segment of ``line_width_px``, and the IoU of those segments is averaged.
    This matches CULane's definition closely while staying vectorised.
    """
    rows = np.linspace(image_height * 0.35, image_height * 0.98, num_rows)
    predicted_x = resample_lane(predicted, rows)
    truth_x = resample_lane(truth, rows)

    valid = ~np.isnan(predicted_x) & ~np.isnan(truth_x)
    if not valid.any():
        return 0.0

    separation = np.abs(predicted_x[valid] - truth_x[valid])
    overlap = np.clip(line_width_px - separation, 0.0, line_width_px)
    union = 2 * line_width_px - overlap
    row_iou = np.where(union > 0, overlap / union, 0.0)

    # Rows where only one lane exists count as zero overlap, not as absent.
    return float(np.sum(row_iou) / num_rows)


def tusimple_accuracy(
    predicted: list[tuple[float, float]],
    truth: list[tuple[float, float]],
    image_height: int,
    tolerance_px: float = 20.0,
    num_rows: int = 56,
) -> float:
    """Fraction of sampled rows where the prediction is within tolerance."""
    rows = np.linspace(image_height * 0.35, image_height * 0.98, num_rows)
    predicted_x = resample_lane(predicted, rows)
    truth_x = resample_lane(truth, rows)

    evaluable = ~np.isnan(truth_x)
    if not evaluable.any():
        return 0.0

    hits = (~np.isnan(predicted_x)) & (np.abs(predicted_x - truth_x) <= tolerance_px)
    return float(np.sum(hits[evaluable]) / np.sum(evaluable))


def evaluate_lanes(
    predicted_per_frame: list[list[list[tuple[float, float]]]],
    truth_per_frame: list[list[list[tuple[float, float]]]],
    image_height: int,
    *,
    iou_threshold: float = 0.5,
) -> LaneMetrics:
    """Evaluate lane predictions frame by frame.

    Each frame is a list of lanes; each lane is a list of ``(x, y)`` points.
    """
    if len(predicted_per_frame) != len(truth_per_frame):
        raise ValueError("prediction/ground-truth frame count mismatch")

    metrics = LaneMetrics(frames_evaluated=len(predicted_per_frame))

    for predicted_lanes, truth_lanes in zip(
        predicted_per_frame, truth_per_frame, strict=True
    ):
        if predicted_lanes:
            metrics.frames_with_prediction += 1

        # Abstention accounting: declining to predict when there is nothing to
        # find is correct behaviour and is scored as such.
        if not predicted_lanes and not truth_lanes:
            metrics.correct_abstentions += 1
            continue
        if predicted_lanes and not truth_lanes:
            metrics.hallucinations += len(predicted_lanes)
            metrics.false_positives += len(predicted_lanes)
            continue
        if not predicted_lanes and truth_lanes:
            metrics.false_negatives += len(truth_lanes)
            continue

        used_truth: set[int] = set()
        for lane in predicted_lanes:
            best_iou, best_index = 0.0, -1
            for index, truth_lane in enumerate(truth_lanes):
                if index in used_truth:
                    continue
                value = lane_iou(lane, truth_lane, image_height)
                if value > best_iou:
                    best_iou, best_index = value, index

            if best_index >= 0 and best_iou >= iou_threshold:
                metrics.true_positives += 1
                used_truth.add(best_index)
                metrics.accuracy_samples.append(
                    tusimple_accuracy(lane, truth_lanes[best_index], image_height)
                )
            else:
                metrics.false_positives += 1

        metrics.false_negatives += len(truth_lanes) - len(used_truth)

    return metrics
