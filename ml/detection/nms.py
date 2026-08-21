"""Non-maximum suppression and box utilities (pure NumPy, no ML dependency)."""

from __future__ import annotations

import numpy as np

from ml.types import BBox, Detection


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two ``(N, 4)`` / ``(M, 4)`` arrays of ``x1y1x2y2`` boxes.

    Returns an ``(N, M)`` matrix. Empty inputs yield a correctly-shaped empty
    matrix rather than raising, so callers need no special-casing.
    """
    boxes_a = np.asarray(boxes_a, dtype=np.float32).reshape(-1, 4) if boxes_a.size else np.empty((0, 4), np.float32)
    boxes_b = np.asarray(boxes_b, dtype=np.float32).reshape(-1, 4) if boxes_b.size else np.empty((0, 4), np.float32)
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0, None) * np.clip(boxes_a[:, 3] - boxes_a[:, 1], 0, None)
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0, None) * np.clip(boxes_b[:, 3] - boxes_b[:, 1], 0, None)

    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])   # (N, M, 2)
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])   # (N, M, 2)
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]

    union = area_a[:, None] + area_b[None, :] - inter
    # Guard against zero-area boxes producing NaN.
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
    max_detections: int | None = None,
) -> list[int]:
    """Greedy non-maximum suppression.

    Returns indices of kept boxes, ordered by descending score.
    """
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return []
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}")

    boxes = boxes.reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if boxes.shape[0] != scores.shape[0]:
        raise ValueError("boxes and scores must have the same length")

    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        best = int(order[0])
        keep.append(best)
        if max_detections is not None and len(keep) >= max_detections:
            break
        if order.size == 1:
            break
        rest = order[1:]
        ious = iou_matrix(boxes[best][None, :], boxes[rest])[0]
        order = rest[ious <= iou_threshold]

    return keep


def class_aware_nms(
    detections: list[Detection],
    iou_threshold: float = 0.45,
    max_detections: int | None = None,
) -> list[Detection]:
    """Run NMS independently per class, then merge and re-rank by confidence.

    Class-aware suppression prevents a high-scoring car from suppressing a
    pedestrian that legitimately overlaps it.
    """
    if not detections:
        return []

    kept: list[Detection] = []
    by_class: dict[str, list[Detection]] = {}
    for det in detections:
        by_class.setdefault(det.class_name, []).append(det)

    for class_dets in by_class.values():
        boxes = np.array([d.bbox.to_list() for d in class_dets], dtype=np.float32)
        scores = np.array([d.confidence for d in class_dets], dtype=np.float32)
        for idx in nms(boxes, scores, iou_threshold):
            kept.append(class_dets[idx])

    kept.sort(key=lambda d: d.confidence, reverse=True)
    return kept[:max_detections] if max_detections is not None else kept


def merge_duplicates(
    detections: list[Detection], containment_threshold: float = 0.85
) -> list[Detection]:
    """Drop boxes almost entirely contained inside a higher-scoring box.

    NMS alone misses this case: a small box nested inside a large one has low
    IoU but is usually a duplicate detection of the same object.
    """
    if len(detections) < 2:
        return list(detections)

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []

    for det in ordered:
        redundant = False
        for keeper in kept:
            if keeper.class_name != det.class_name:
                continue
            inter_x1 = max(det.bbox.x1, keeper.bbox.x1)
            inter_y1 = max(det.bbox.y1, keeper.bbox.y1)
            inter_x2 = min(det.bbox.x2, keeper.bbox.x2)
            inter_y2 = min(det.bbox.y2, keeper.bbox.y2)
            inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
            smaller = min(det.bbox.area, keeper.bbox.area)
            if smaller > 0 and inter / smaller >= containment_threshold:
                redundant = True
                break
        if not redundant:
            kept.append(det)

    return kept


def scale_detections(detections: list[Detection], sx: float, sy: float) -> list[Detection]:
    """Rescale detection boxes, e.g. from network input space back to frame space."""
    for det in detections:
        det.bbox = det.bbox.scale(sx, sy)
    return detections


def clip_detections(detections: list[Detection], width: int, height: int) -> list[Detection]:
    """Clamp boxes to frame bounds and drop degenerate ones."""
    result: list[Detection] = []
    for det in detections:
        clipped = det.bbox.clip(float(width), float(height))
        if clipped.width >= 1.0 and clipped.height >= 1.0:
            det.bbox = clipped
            result.append(det)
    return result


def letterbox(
    image: np.ndarray, target_width: int, target_height: int, pad_value: int = 114
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Aspect-preserving resize with symmetric padding.

    Returns ``(image, scale, (pad_x, pad_y))`` so detections can be mapped back
    to original coordinates with ``(x - pad_x) / scale``.
    """
    import cv2

    h, w = image.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("cannot letterbox an empty image")

    scale = min(target_width / w, target_height / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (target_width - new_w) // 2
    pad_y = (target_height - new_h) // 2

    if image.ndim == 2:
        canvas = np.full((target_height, target_width), pad_value, dtype=image.dtype)
    else:
        canvas = np.full((target_height, target_width, image.shape[2]), pad_value, dtype=image.dtype)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    return canvas, scale, (pad_x, pad_y)


def unletterbox_bbox(bbox: BBox, scale: float, pad: tuple[int, int]) -> BBox:
    """Invert :func:`letterbox` for a single box."""
    pad_x, pad_y = pad
    s = scale if scale > 0 else 1.0
    return BBox(
        (bbox.x1 - pad_x) / s,
        (bbox.y1 - pad_y) / s,
        (bbox.x2 - pad_x) / s,
        (bbox.y2 - pad_y) / s,
    )
