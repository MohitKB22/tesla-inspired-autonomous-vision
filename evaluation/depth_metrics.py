"""Monocular depth metrics: AbsRel, RMSE, log RMSE and threshold accuracies.

Standard Eigen-style metrics. One important caveat is enforced in code rather
than left to the reader:

**Uncalibrated predictions are not directly comparable to metric ground truth.**
When the pipeline runs without a camera calibration its distances are relative,
so comparing them to metres measures scale error, not depth error. Passing
``align_scale=True`` fits a single median scale factor before scoring, which is
the standard protocol for scale-ambiguous monocular methods - and the report
records that alignment was applied, so the number is never mistaken for a
calibrated result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class DepthMetrics:
    """Aggregate depth metrics."""

    samples: int = 0
    abs_rel: float = 0.0
    sq_rel: float = 0.0
    rmse: float = 0.0
    rmse_log: float = 0.0
    delta_1: float = 0.0    # ratio within 1.25
    delta_2: float = 0.0    # within 1.25^2
    delta_3: float = 0.0    # within 1.25^3
    scale_aligned: bool = False
    scale_factor: float | None = None
    metric_predictions: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "abs_rel": round(self.abs_rel, 4),
            "sq_rel": round(self.sq_rel, 4),
            "rmse_m": round(self.rmse, 4),
            "rmse_log": round(self.rmse_log, 4),
            "delta_1.25": round(self.delta_1, 4),
            "delta_1.25^2": round(self.delta_2, 4),
            "delta_1.25^3": round(self.delta_3, 4),
            "scale_aligned": self.scale_aligned,
            "scale_factor": None if self.scale_factor is None else round(self.scale_factor, 4),
            "metric_predictions": self.metric_predictions,
            "interpretation": (
                "Predictions were metric; values are directly comparable."
                if self.metric_predictions
                else "Predictions were NOT metric. A median scale factor was fitted "
                     "before scoring, so these measure relative depth accuracy only."
            ),
        }


def evaluate_depth(
    predicted_m: list[float],
    ground_truth_m: list[float],
    *,
    align_scale: bool = True,
    metric_predictions: bool = False,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
) -> DepthMetrics:
    """Compare predicted distances against ground truth.

    Samples outside ``[min_depth, max_depth]`` are excluded, matching the KITTI
    evaluation convention - very near and very far ground truth is unreliable.
    """
    if len(predicted_m) != len(ground_truth_m):
        raise ValueError("prediction/ground-truth length mismatch")

    predicted = np.asarray(predicted_m, dtype=np.float64)
    truth = np.asarray(ground_truth_m, dtype=np.float64)

    valid = (
        np.isfinite(predicted) & np.isfinite(truth)
        & (truth >= min_depth) & (truth <= max_depth)
        & (predicted > 0)
    )
    predicted, truth = predicted[valid], truth[valid]

    metrics = DepthMetrics(
        samples=int(predicted.size), metric_predictions=metric_predictions
    )
    if predicted.size == 0:
        return metrics

    if align_scale and not metric_predictions:
        # Median ratio is the standard scale-ambiguity correction; it is robust
        # to the outliers a monocular estimator inevitably produces.
        scale = float(np.median(truth) / np.median(predicted)) if np.median(predicted) > 0 else 1.0
        predicted = predicted * scale
        metrics.scale_aligned = True
        metrics.scale_factor = scale

    difference = predicted - truth
    metrics.abs_rel = float(np.mean(np.abs(difference) / truth))
    metrics.sq_rel = float(np.mean(difference ** 2 / truth))
    metrics.rmse = float(np.sqrt(np.mean(difference ** 2)))
    metrics.rmse_log = float(
        np.sqrt(np.mean((np.log(np.maximum(predicted, 1e-6)) - np.log(truth)) ** 2))
    )

    ratio = np.maximum(predicted / truth, truth / predicted)
    metrics.delta_1 = float(np.mean(ratio < 1.25))
    metrics.delta_2 = float(np.mean(ratio < 1.25 ** 2))
    metrics.delta_3 = float(np.mean(ratio < 1.25 ** 3))

    return metrics
