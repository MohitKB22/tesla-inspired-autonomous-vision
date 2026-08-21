"""Multi-object tracking metrics: MOTA, MOTP, IDF1 and identity switches.

Definitions follow the CLEAR MOT and IDF1 papers:

* **MOTA** = 1 - (FN + FP + IDSW) / GT. It can be negative when false positives
  outnumber ground-truth objects, which is informative rather than a bug.
* **MOTP** = mean IoU of matched pairs. Measures localisation quality only.
* **IDF1** = F1 over identity-consistent matches, computed here with a greedy
  global assignment between track IDs and ground-truth IDs.
* **IDSW** counts how often a ground-truth object's assigned track ID changes.

Note that MOTA and IDF1 answer different questions: MOTA is dominated by
detection quality, IDF1 by association quality. A tracker can improve one while
degrading the other, so both are reported.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ml.detection.nms import iou_matrix
from ml.types import Track


@dataclass
class TrackingMetrics:
    """Aggregate tracking metrics over a sequence."""

    frames: int = 0
    ground_truth_count: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    identity_switches: int = 0
    matched_ious: list[float] = field(default_factory=list)
    #: (track_id, gt_id) -> number of frames matched together.
    id_pairs: dict[tuple[int, int], int] = field(default_factory=lambda: defaultdict(int))
    track_frames: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    gt_frames: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    @property
    def mota(self) -> float:
        if self.ground_truth_count == 0:
            return 0.0
        errors = self.false_negatives + self.false_positives + self.identity_switches
        return 1.0 - errors / self.ground_truth_count

    @property
    def motp(self) -> float:
        return float(np.mean(self.matched_ious)) if self.matched_ious else 0.0

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else 0.0

    def idf1(self) -> float:
        """Greedy identity F1 over the track-to-ground-truth pairing."""
        if not self.id_pairs:
            return 0.0

        # Greedily bind each track id to the gt id it co-occurred with most.
        ordered = sorted(self.id_pairs.items(), key=lambda kv: kv[1], reverse=True)
        used_tracks: set[int] = set()
        used_gt: set[int] = set()
        identity_true_positives = 0

        for (track_id, gt_id), count in ordered:
            if track_id in used_tracks or gt_id in used_gt:
                continue
            identity_true_positives += count
            used_tracks.add(track_id)
            used_gt.add(gt_id)

        total_predicted = sum(self.track_frames.values())
        total_truth = sum(self.gt_frames.values())
        if total_predicted + total_truth == 0:
            return 0.0
        return 2 * identity_true_positives / (total_predicted + total_truth)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "ground_truth_objects": self.ground_truth_count,
            "MOTA": round(self.mota, 4),
            "MOTP": round(self.motp, 4),
            "IDF1": round(self.idf1(), 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "identity_switches": self.identity_switches,
            "unique_track_ids": len(self.track_frames),
            "unique_gt_ids": len(self.gt_frames),
        }


def evaluate_tracking(
    tracks_per_frame: list[list[Track]],
    ground_truth_per_frame: list[list[tuple[int, list[float], str]]],
    iou_threshold: float = 0.5,
) -> TrackingMetrics:
    """Evaluate a tracked sequence.

    Args:
        tracks_per_frame: predicted tracks for each frame.
        ground_truth_per_frame: for each frame, ``(gt_id, [x1,y1,x2,y2], class)``.
        iou_threshold: minimum IoU for a match.
    """
    if len(tracks_per_frame) != len(ground_truth_per_frame):
        raise ValueError("track/ground-truth frame count mismatch")

    metrics = TrackingMetrics(frames=len(tracks_per_frame))
    #: gt_id -> the track id it was matched to in the previous frame.
    previous_assignment: dict[int, int] = {}

    for tracks, truths in zip(tracks_per_frame, ground_truth_per_frame, strict=True):
        confirmed = [t for t in tracks if t.confirmed]
        metrics.ground_truth_count += len(truths)

        for track in confirmed:
            metrics.track_frames[track.track_id] += 1
        for gt_id, _, _ in truths:
            metrics.gt_frames[gt_id] += 1

        if not confirmed or not truths:
            metrics.false_negatives += len(truths)
            metrics.false_positives += len(confirmed)
            if not truths:
                previous_assignment.clear()
            continue

        track_boxes = np.array([t.bbox.to_list() for t in confirmed], dtype=np.float32)
        gt_boxes = np.array([box for _, box, _ in truths], dtype=np.float32)
        ious = iou_matrix(track_boxes, gt_boxes)

        # Class gating mirrors the tracker's own behaviour.
        for row, track in enumerate(confirmed):
            for col, (_, _, gt_class) in enumerate(truths):
                if gt_class and track.class_name != gt_class:
                    ious[row, col] = 0.0

        used_rows: set[int] = set()
        used_cols: set[int] = set()
        assignment: dict[int, int] = {}

        flat_order = np.argsort(-ious, axis=None, kind="stable")
        for flat_index in flat_order:
            row, col = np.unravel_index(flat_index, ious.shape)
            row, col = int(row), int(col)
            if ious[row, col] < iou_threshold:
                break
            if row in used_rows or col in used_cols:
                continue

            used_rows.add(row)
            used_cols.add(col)
            track_id = confirmed[row].track_id
            gt_id = truths[col][0]

            metrics.true_positives += 1
            metrics.matched_ious.append(float(ious[row, col]))
            metrics.id_pairs[(track_id, gt_id)] += 1
            assignment[gt_id] = track_id

            # An identity switch is a gt object whose track id changed.
            if gt_id in previous_assignment and previous_assignment[gt_id] != track_id:
                metrics.identity_switches += 1

        metrics.false_positives += len(confirmed) - len(used_rows)
        metrics.false_negatives += len(truths) - len(used_cols)

        # Carry forward only objects still visible, so a reappearing object after
        # a long gap is not automatically counted as a switch.
        previous_assignment = assignment

    return metrics
