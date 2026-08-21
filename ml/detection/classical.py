"""Classical OpenCV detector - the always-available fallback backend.

This backend exists so the platform is fully functional on a clean CPU-only
machine with no downloaded weights. It combines four independent,
well-understood signals:

1. **Road-plane contrast.** The road surface is the dominant colour in the lower
   image region; anything on it that differs strongly is an object candidate.
   This is the primary proposal source because - unlike motion segmentation - it
   works with a *moving* camera, which is the normal dashcam case.
2. **Motion segmentation** (MOG2 background subtraction) adds candidates when the
   camera is roughly static (fixed-camera footage, stopped at a light).
3. **HOG + linear SVM** (OpenCV's bundled people detector) proposes pedestrians.
4. **Colour/shape analysis** in HSV proposes traffic lights and traffic signs.

Its accuracy is far below a trained detector, and the platform says so: the
backend reports its limitations through :attr:`info`, the dashboard shows the
active backend, and evaluation reports label results as ``classical``. It is a
real detector operating on real pixels - not a stand-in for one.
"""

from __future__ import annotations

import cv2
import numpy as np

from ml.base import ModelInfo
from ml.detection.base import BaseDetector, DetectionConfig
from ml.types import BBox, Detection

# Aspect-ratio and area bands used to map a motion blob to a vehicle class.
# Deliberately conservative: ambiguous blobs are dropped, not guessed.
_VEHICLE_BANDS: tuple[tuple[str, float, float, float, float], ...] = (
    # (class, min_aspect, max_aspect, min_area_ratio, max_area_ratio)
    ("bus", 1.05, 2.10, 0.030, 0.400),
    ("truck", 1.00, 2.30, 0.012, 0.220),
    ("car", 1.15, 3.20, 0.0018, 0.150),
    ("motorcycle", 0.45, 1.05, 0.0010, 0.030),
    ("bicycle", 0.40, 1.00, 0.0008, 0.025),
)


class ClassicalDetector(BaseDetector):
    """Motion + HOG + colour detector requiring no model weights."""

    def __init__(
        self,
        config: DetectionConfig | None = None,
        *,
        enable_hog: bool = True,
        enable_motion: bool = True,
        enable_colour: bool = True,
        enable_road_contrast: bool = True,
        history: int = 180,
        var_threshold: float = 28.0,
        road_top_ratio: float = 0.44,
    ) -> None:
        super().__init__(config)
        self.enable_hog = enable_hog
        self.enable_motion = enable_motion
        self.enable_colour = enable_colour
        self.enable_road_contrast = enable_road_contrast
        self.road_top_ratio = road_top_ratio
        self._history = history
        self._var_threshold = var_threshold

        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._frames_seen = 0
        # MOG2 needs a burn-in period before its foreground mask is meaningful.
        self._warmup_frames = 12

        self._hog: cv2.HOGDescriptor | None = None
        if enable_hog:
            try:
                self._hog = cv2.HOGDescriptor()
                self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            except cv2.error:  # pragma: no cover - depends on OpenCV build
                self._hog = None

    # ------------------------------------------------------------------ info

    @property
    def info(self) -> ModelInfo:
        degraded_from, degraded_reason = self.degradation
        return ModelInfo(
            name="classical-cv",
            stage="detection",
            backend="classical",
            version="1.0.0",
            available=True,
            device="cpu",
            degraded_from=degraded_from,
            degraded_reason=degraded_reason,
            limitations=[
                "Substantially lower accuracy than a trained detector.",
                "Road-plane contrast assumes a visibly uniform road surface; wet "
                "asphalt, heavy shadows and patchwork repairs produce false "
                "positives, and a vehicle the same colour as the road is missed.",
                "Motion segmentation only contributes with a roughly static "
                f"camera, and needs ~{self._warmup_frames} frames of burn-in.",
                "Vehicle sub-classes (car/truck/bus/motorcycle) are inferred from "
                "blob geometry alone, so confusion between them is common.",
                "Degrades sharply at night, in rain and against low contrast.",
            ],
        )

    def reset(self) -> None:
        """Rebuild the background model - call when a new video job starts."""
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=self._history, varThreshold=self._var_threshold, detectShadows=True
        )
        self._frames_seen = 0

    # ------------------------------------------------------------- inference

    def detect(
        self, frame: np.ndarray, frame_id: int = 0, timestamp: float = 0.0
    ) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        height, width = frame.shape[:2]
        self._frames_seen += 1
        detections: list[Detection] = []

        if self.enable_road_contrast:
            detections.extend(self._detect_road_contrast(frame, width, height))
        if self.enable_motion:
            detections.extend(self._detect_motion(frame, width, height))
        if self.enable_hog and self._hog is not None:
            detections.extend(self._detect_pedestrians(frame, width, height))
        if self.enable_colour:
            detections.extend(self._detect_traffic_lights(frame, width, height))
            detections.extend(self._detect_signs(frame, width, height))

        return self.postprocess(detections, width, height, frame_id, timestamp)

    # ------------------------------------------------------------- internals

    def _detect_road_contrast(
        self, frame: np.ndarray, width: int, height: int
    ) -> list[Detection]:
        """Propose objects as regions on the road that differ from the road.

        Works by modelling the road surface rather than the background over time,
        so it is unaffected by ego motion - which makes it the right primary
        signal for dashcam footage, where MOG2 sees the entire frame as
        foreground.

        The road colour is taken as the *median* of the lower-centre region. The
        median is used deliberately: the region contains vehicles and markings as
        well as asphalt, and the median ignores them as long as road pixels are
        the plurality, which they are for any normal forward view.
        """
        road_top = int(height * self.road_top_ratio)
        roi = frame[road_top:, :]
        if roi.size == 0:
            return []

        blurred = cv2.GaussianBlur(roi, (5, 5), 0)
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)

        # Sample the lower-central wedge, which is almost always road surface.
        sample = lab[int(roi.shape[0] * 0.55):, int(width * 0.28):int(width * 0.72)]
        if sample.size == 0:
            return []
        road_colour = np.median(sample.reshape(-1, 3), axis=0)

        # CIELAB distance approximates perceptual difference far better than BGR,
        # so one threshold works across lighting conditions.
        distance = np.linalg.norm(lab.astype(np.float32) - road_colour, axis=2)
        spread = float(np.median(np.abs(distance - np.median(distance)))) or 1.0
        threshold = float(np.clip(np.median(distance) + 4.0 * spread, 18.0, 90.0))

        mask = (distance > threshold).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)

        # Lane markings are long, thin and bright - erode them away so they do
        # not become "vehicles".
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(width * height)
        detections: list[Detection] = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 10 or h < 8:
                continue
            area_ratio = (w * h) / frame_area
            aspect = w / max(h, 1)
            fill = cv2.contourArea(contour) / max(w * h, 1)

            # Objects sit upright on the road; very wide flat blobs are usually
            # shadow bands or road-edge artefacts.
            if fill < 0.35 or aspect > 4.0:
                continue

            absolute_bottom = y + h + road_top
            class_name = self._classify_blob(aspect, area_ratio, absolute_bottom, height)
            if class_name is None:
                continue

            # Confidence rises with how cleanly the blob separates from the road.
            patch = distance[y:y + h, x:x + w]
            separation = float(np.clip(np.mean(patch) / max(threshold, 1.0), 0.0, 3.0))
            confidence = float(
                np.clip(0.30 + 0.18 * separation + 0.22 * fill, 0.0, 0.80)
            )

            detections.append(
                Detection(
                    bbox=BBox(x, y + road_top, x + w, y + h + road_top),
                    confidence=confidence,
                    class_name=class_name,
                    attributes={
                        "source": "road-contrast",
                        "fill": round(float(fill), 3),
                        "separation": round(separation, 3),
                    },
                )
            )

        return detections

    def _detect_motion(self, frame: np.ndarray, width: int, height: int) -> list[Detection]:
        """Propose vehicles from foreground blobs."""
        mask = self._bg.apply(frame)
        if self._frames_seen <= self._warmup_frames:
            return []  # background model not yet reliable - emit nothing

        # 127 is MOG2's shadow label; keep only hard foreground.
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(width * height)
        detections: list[Detection] = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 12 or h < 12:
                continue
            area_ratio = (w * h) / frame_area
            aspect = w / max(h, 1)
            fill = cv2.contourArea(contour) / max(w * h, 1)
            if fill < 0.28:      # sparse blob: usually noise or a shadow edge
                continue

            class_name = self._classify_blob(aspect, area_ratio, y + h, height)
            if class_name is None:
                continue

            # Confidence from blob solidity and size - capped well below 1.0
            # because this is a weak, geometry-based classifier.
            confidence = float(
                np.clip(0.34 + 0.40 * fill + 0.10 * min(area_ratio * 12, 1.0), 0.0, 0.82)
            )
            detections.append(
                Detection(
                    bbox=BBox(x, y, x + w, y + h),
                    confidence=confidence,
                    class_name=class_name,
                    attributes={"source": "motion", "fill": round(float(fill), 3)},
                )
            )

        return detections

    @staticmethod
    def _classify_blob(
        aspect: float, area_ratio: float, bottom_y: int, height: int
    ) -> str | None:
        """Map blob geometry to a class, or ``None`` when ambiguous."""
        # Objects whose base sits above the horizon are not road users.
        if bottom_y < height * 0.42:
            return None
        for class_name, min_a, max_a, min_area, max_area in _VEHICLE_BANDS:
            if min_a <= aspect <= max_a and min_area <= area_ratio <= max_area:
                return class_name
        return None

    def _detect_pedestrians(
        self, frame: np.ndarray, width: int, height: int
    ) -> list[Detection]:
        """HOG + SVM people detection on a downscaled frame for speed."""
        if self._hog is None:
            return []
        target_w = 480
        scale = min(1.0, target_w / max(width, 1))
        small = (
            cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
            if scale < 1.0
            else frame
        )
        if small.shape[0] < 128 or small.shape[1] < 64:
            return []  # HOG's detection window will not fit

        try:
            rects, weights = self._hog.detectMultiScale(
                small, winStride=(8, 8), padding=(8, 8), scale=1.06
            )
        except cv2.error:  # pragma: no cover - malformed frame sizes
            return []

        detections: list[Detection] = []
        inv = 1.0 / scale if scale > 0 else 1.0
        weights_flat = np.asarray(weights, dtype=np.float64).reshape(-1)
        for i, (x, y, w, h) in enumerate(rects):
            weight = float(weights_flat[i]) if i < weights_flat.size else 0.5
            # OpenCV's SVM margin is unbounded; squash it into a calibrated-ish
            # confidence and cap it - this detector is not that certain.
            confidence = float(np.clip(0.30 + 0.22 * weight, 0.0, 0.88))
            detections.append(
                Detection(
                    bbox=BBox(x * inv, y * inv, (x + w) * inv, (y + h) * inv),
                    confidence=confidence,
                    class_name="pedestrian",
                    attributes={"source": "hog"},
                )
            )
        return detections

    def _detect_traffic_lights(
        self, frame: np.ndarray, width: int, height: int
    ) -> list[Detection]:
        """Find small saturated red/yellow/green blobs in the upper image region."""
        roi_bottom = int(height * 0.62)
        roi = frame[:roi_bottom, :]
        if roi.size == 0:
            return []
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        bands = {
            "red": [((0, 120, 120), (10, 255, 255)), ((170, 120, 120), (180, 255, 255))],
            "yellow": [((18, 120, 140), (33, 255, 255))],
            "green": [((45, 90, 110), (85, 255, 255))],
        }

        frame_area = float(width * height)
        detections: list[Detection] = []

        for state, ranges in bands.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h
                if area < 24 or area / frame_area > 0.02:
                    continue
                aspect = w / max(h, 1)
                if not 0.5 <= aspect <= 2.0:   # lamps are roughly square
                    continue
                circularity = cv2.contourArea(contour) / max(np.pi * (max(w, h) / 2) ** 2, 1)
                if circularity < 0.45:
                    continue
                detections.append(
                    Detection(
                        bbox=BBox(x, y, x + w, y + h),
                        confidence=float(np.clip(0.35 + 0.45 * circularity, 0.0, 0.80)),
                        class_name="traffic_light",
                        attributes={"source": "colour", "light_state": state},
                    )
                )

        return detections

    def _detect_signs(self, frame: np.ndarray, width: int, height: int) -> list[Detection]:
        """Find red-bordered or blue polygonal shapes typical of road signs."""
        roi_bottom = int(height * 0.70)
        roi = frame[:roi_bottom, :]
        if roi.size == 0:
            return []
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        red = cv2.inRange(hsv, np.array((0, 110, 80), np.uint8), np.array((10, 255, 255), np.uint8))
        red |= cv2.inRange(
            hsv, np.array((168, 110, 80), np.uint8), np.array((180, 255, 255), np.uint8)
        )
        blue = cv2.inRange(
            hsv, np.array((100, 130, 70), np.uint8), np.array((130, 255, 255), np.uint8)
        )
        mask = cv2.morphologyEx(red | blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(width * height)
        detections: list[Detection] = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            if area < 120 or area / frame_area > 0.05:
                continue
            aspect = w / max(h, 1)
            if not 0.65 <= aspect <= 1.55:     # signs are near-square/circular
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
            vertices = len(approx)
            if vertices < 3 or vertices > 10:
                continue
            fill = cv2.contourArea(contour) / max(area, 1)
            if fill < 0.45:
                continue

            detections.append(
                Detection(
                    bbox=BBox(x, y, x + w, y + h),
                    confidence=float(np.clip(0.32 + 0.40 * fill, 0.0, 0.78)),
                    class_name="traffic_sign",
                    # Shape alone cannot identify the sign; the recogniser stage
                    # refines this and leaves "unknown" when it cannot tell.
                    attributes={"source": "colour", "vertices": vertices, "sign_type": "unknown"},
                )
            )

        return detections
