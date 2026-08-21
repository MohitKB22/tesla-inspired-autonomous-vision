"""Evaluation metrics and reporting.

Every metric here is implemented from its published definition rather than
imported from a benchmark toolkit, so the matching rules are visible and
auditable. Where a dataset cannot support a metric it is reported as ``null``
with a reason - never estimated, never quietly omitted.
"""

from __future__ import annotations

from evaluation.depth_metrics import DepthMetrics, evaluate_depth
from evaluation.detection_metrics import (
    ClassMetrics,
    DetectionMetrics,
    average_precision,
    evaluate_at_thresholds,
    evaluate_detections,
    match_detections,
)
from evaluation.lane_metrics import (
    LaneMetrics,
    evaluate_lanes,
    lane_iou,
    resample_lane,
    tusimple_accuracy,
)
from evaluation.report import RunContext, build_report, render_markdown, write_report
from evaluation.tracking_metrics import TrackingMetrics, evaluate_tracking

__all__ = [
    "ClassMetrics",
    "DepthMetrics",
    "DetectionMetrics",
    "LaneMetrics",
    "RunContext",
    "TrackingMetrics",
    "average_precision",
    "build_report",
    "evaluate_at_thresholds",
    "evaluate_depth",
    "evaluate_detections",
    "evaluate_lanes",
    "evaluate_tracking",
    "lane_iou",
    "match_detections",
    "render_markdown",
    "resample_lane",
    "tusimple_accuracy",
    "write_report",
]
