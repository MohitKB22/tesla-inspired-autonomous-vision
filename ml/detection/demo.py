"""Deterministic demo detector.

Produces reproducible synthetic detections so the dashboard, WebSocket stream and
E2E tests can be exercised without any model weights. Every result it emits is
flagged ``demo`` upstream and the dashboard renders a DEMO watermark over the
video - demo output is never presented as real inference.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ml.base import ModelInfo
from ml.detection.base import BaseDetector
from ml.types import BBox, Detection

# Scripted actors: (class, lane offset, start depth, speed, size prior)
_ACTORS: tuple[tuple[str, float, float, float, float], ...] = (
    ("car", 0.00, 0.55, 0.012, 1.00),
    ("car", -0.22, 0.35, 0.006, 0.85),
    ("truck", 0.26, 0.20, 0.004, 1.45),
    ("pedestrian", -0.38, 0.62, 0.009, 0.42),
    ("bicycle", 0.36, 0.48, 0.007, 0.55),
    ("traffic_light", 0.18, 0.90, 0.000, 0.28),
    ("traffic_sign", -0.44, 0.86, 0.000, 0.30),
)


class DemoDetector(BaseDetector):
    """Detector that synthesises a repeatable driving scene.

    The scene is a pure function of ``frame_id``, so two runs over the same video
    produce identical results - which is what makes it usable as a fixture in
    integration and E2E tests.
    """

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name="demo-scene",
            stage="detection",
            backend="demo",
            version="1.0.0",
            available=True,
            device="cpu",
            limitations=[
                "Synthetic output - not derived from the input frames at all.",
                "For UI, streaming and test fixtures only.",
                "Every payload is flagged demo=true and watermarked in the dashboard.",
            ],
        )

    def detect(
        self, frame: np.ndarray, frame_id: int = 0, timestamp: float = 0.0
    ) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []
        height, width = frame.shape[:2]
        horizon = height * 0.46
        detections: list[Detection] = []

        for index, (class_name, lane_offset, depth0, speed, size_prior) in enumerate(_ACTORS):
            # Depth in [0, 1]: 0 = at the camera, 1 = at the horizon. Loops smoothly.
            phase = (depth0 + speed * frame_id) % 1.0
            depth = 1.0 - phase if index % 2 == 0 else phase

            # Perspective projection: objects shrink and rise toward the horizon.
            perspective = 0.12 + 0.88 * (1.0 - depth) ** 1.6
            box_h = height * 0.34 * perspective * size_prior
            box_w = box_h * (
                0.45 if class_name in ("pedestrian", "traffic_light", "traffic_sign")
                else 1.25 if class_name == "bicycle"
                else 1.55
            )

            ground_y = horizon + (height - horizon) * (1.0 - depth) ** 1.35
            sway = math.sin((frame_id + index * 17) * 0.035) * width * 0.012
            center_x = width * (0.5 + lane_offset * (0.35 + 0.65 * (1.0 - depth))) + sway

            if class_name in ("traffic_light", "traffic_sign"):
                ground_y = horizon - height * 0.05 * perspective   # mounted above the road

            bbox = BBox(
                center_x - box_w / 2.0,
                ground_y - box_h,
                center_x + box_w / 2.0,
                ground_y,
            ).clip(float(width), float(height))

            if bbox.width < 4 or bbox.height < 4:
                continue

            # Confidence decays with distance, as a real detector's would.
            confidence = float(np.clip(0.96 - 0.42 * depth, 0.20, 0.99))

            attributes: dict[str, Any] = {"demo": True}
            if class_name == "traffic_light":
                attributes["light_state"] = ("red", "green", "yellow")[(frame_id // 90) % 3]
            if class_name == "traffic_sign":
                attributes["sign_type"] = "speed_limit"
                attributes["value"] = "50"

            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=confidence,
                    class_name=class_name,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    attributes=attributes,
                )
            )

        return self.postprocess(detections, width, height, frame_id, timestamp)
