"""Traffic sign and traffic light recognition.

Two responsibilities:

1. **Traffic light state** - classify the illuminated lamp inside a detected
   traffic-light box as red / yellow / green, using HSV colour mass.
2. **Sign type** - assign a coarse type (stop / warning / prohibitory /
   informational) from colour and contour shape, and optionally refine it with a
   trained classifier when one is configured.

Both return ``unknown`` when the evidence is ambiguous. That is a deliberate
product decision: a wrong "green" is far more damaging than an honest "unknown",
and the dashboard renders unknown states in a neutral colour so they read as
missing information rather than a result.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ml.base import ModelInfo, SignRecognizer
from ml.types import BBox, Detection, SignDetection, TrafficLightState


@dataclass
class SignConfig:
    """Tuning parameters for sign / light recognition."""

    enabled: bool = True
    min_area_px: int = 120
    max_area_ratio: float = 0.05
    #: A lamp must exceed these HSV thresholds to count as illuminated.
    light_min_saturation: int = 90
    light_min_value: int = 90
    #: The winning colour must hold this share of the lit mass to be reported.
    light_dominance_ratio: float = 1.6
    #: Minimum fraction of the box that must be lit at all.
    light_min_lit_fraction: float = 0.02
    unknown_when_ambiguous: bool = True
    #: Optional path to a trained sign classifier (GTSRB-style). Blank = off.
    classifier_weights: str | None = None

    def __post_init__(self) -> None:
        if self.min_area_px < 1:
            raise ValueError("min_area_px must be >= 1")
        if not 0.0 < self.max_area_ratio <= 1.0:
            raise ValueError("max_area_ratio must be in (0, 1]")


# HSV bands for lamp colours. Red wraps the hue circle, so it needs two bands.
_LIGHT_BANDS: dict[str, tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]] = {
    "red": (((0, 100, 90), (10, 255, 255)), ((168, 100, 90), (180, 255, 255))),
    "yellow": (((16, 100, 110), (34, 255, 255)),),
    "green": (((45, 70, 90), (90, 255, 255)),),
}


class ColourShapeSignRecognizer(SignRecognizer):
    """Colour + shape recogniser with an optional learned classifier head."""

    def __init__(self, config: SignConfig | None = None) -> None:
        self.config = config or SignConfig()
        self._classifier = None
        self._classifier_error: str | None = None
        if self.config.classifier_weights:
            self._try_load_classifier()

    # ------------------------------------------------------------------ info

    @property
    def info(self) -> ModelInfo:
        limitations = [
            "Traffic-light state comes from lamp colour mass; small, distant, "
            "backlit or motion-blurred lights return 'unknown'.",
            "Sign type is inferred from colour and contour shape only - it "
            "cannot read sign contents without a trained classifier.",
            "Speed-limit *values* require a GTSRB-style classifier; without one "
            "the value field stays null.",
            "Tuned for European/North American sign conventions.",
        ]
        if self._classifier_error:
            limitations.insert(0, f"classifier unavailable: {self._classifier_error}")
        return ModelInfo(
            name="colour-shape-signs",
            stage="traffic_signs",
            backend="classical" if self._classifier is None else "classifier",
            version="1.0.0",
            available=True,
            device="cpu",
            weights_path=self.config.classifier_weights,
            error=self._classifier_error,
            limitations=limitations,
        )

    def _try_load_classifier(self) -> None:
        """Attempt to load an optional sign classifier; never fatal."""
        try:  # pragma: no cover - exercised only with the ml extras installed
            from pathlib import Path

            import torch

            path = Path(self.config.classifier_weights or "")
            if not path.exists():
                self._classifier_error = f"weights not found at {path}"
                return
            self._classifier = torch.jit.load(str(path), map_location="cpu").eval()
        except ImportError as exc:
            self._classifier_error = f"torch not installed ({exc})"
        except Exception as exc:
            self._classifier_error = f"failed to load classifier: {exc}"

    # ------------------------------------------------------------- inference

    def recognize(
        self, frame: np.ndarray, detections: list[Detection] | None = None
    ) -> list[SignDetection]:
        if not self.config.enabled or frame is None or frame.size == 0:
            return []
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        height, width = frame.shape[:2]
        frame_area = float(height * width)
        results: list[SignDetection] = []

        for det in detections or []:
            if det.class_name not in ("traffic_light", "traffic_sign"):
                continue
            box = det.bbox.clip(float(width), float(height))
            if box.area < self.config.min_area_px:
                continue
            if box.area / frame_area > self.config.max_area_ratio:
                continue

            crop = frame[int(box.y1):int(box.y2), int(box.x1):int(box.x2)]
            if crop.size == 0:
                continue

            if det.class_name == "traffic_light":
                state, state_conf = self.classify_light_state(crop)
                results.append(
                    SignDetection(
                        bbox=box,
                        confidence=float(det.confidence * state_conf),
                        sign_type="traffic_light",
                        light_state=state,
                        value=None,
                    )
                )
            else:
                sign_type, value, type_conf = self.classify_sign(crop)
                results.append(
                    SignDetection(
                        bbox=box,
                        confidence=float(det.confidence * type_conf),
                        sign_type=sign_type,
                        light_state=TrafficLightState.UNKNOWN,
                        value=value,
                    )
                )

        return results

    # ------------------------------------------------------ light state

    def classify_light_state(self, crop: np.ndarray) -> tuple[TrafficLightState, float]:
        """Determine which lamp is lit inside a traffic-light crop.

        Returns ``(state, confidence)``. Confidence is a multiplier applied to
        the detector's own confidence, so an ambiguous state degrades the whole
        detection rather than being reported at full strength.
        """
        if crop.size == 0:
            return TrafficLightState.UNKNOWN, 0.5

        cfg = self.config
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        total_pixels = float(hsv.shape[0] * hsv.shape[1])
        if total_pixels == 0:
            return TrafficLightState.UNKNOWN, 0.5

        masses: dict[str, float] = {}
        for colour, bands in _LIGHT_BANDS.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in bands:
                lo_arr = np.array(
                    (lo[0], max(lo[1], cfg.light_min_saturation), max(lo[2], cfg.light_min_value)),
                    np.uint8,
                )
                mask |= cv2.inRange(hsv, lo_arr, np.array(hi, np.uint8))
            masses[colour] = float(np.count_nonzero(mask))

        lit_fraction = sum(masses.values()) / total_pixels
        if lit_fraction < cfg.light_min_lit_fraction:
            return TrafficLightState.UNKNOWN, 0.5  # nothing convincingly lit

        ordered = sorted(masses.items(), key=lambda kv: kv[1], reverse=True)
        best_colour, best_mass = ordered[0]
        runner_mass = ordered[1][1] if len(ordered) > 1 else 0.0

        if best_mass <= 0:
            return TrafficLightState.UNKNOWN, 0.5
        # Require the winner to clearly dominate; a red/yellow tie is unknown.
        dominance = best_mass / max(runner_mass, 1.0)
        if cfg.unknown_when_ambiguous and dominance < cfg.light_dominance_ratio:
            return TrafficLightState.UNKNOWN, 0.55

        confidence = float(
            np.clip(0.6 + 0.15 * min(dominance / cfg.light_dominance_ratio, 2.0), 0.0, 1.0)
        )
        return TrafficLightState(best_colour), confidence

    # -------------------------------------------------------- sign type

    def classify_sign(self, crop: np.ndarray) -> tuple[str, str | None, float]:
        """Classify a sign crop into a coarse type.

        Returns ``(sign_type, value, confidence_multiplier)``. ``value`` (e.g. a
        speed limit) is only ever populated by a trained classifier - shape and
        colour alone cannot read a number, and the platform will not guess one.
        """
        if crop.size == 0:
            return "unknown", None, 0.5

        if self._classifier is not None:  # pragma: no cover - needs ml extras
            predicted = self._classify_with_model(crop)
            if predicted is not None:
                return predicted

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        total = float(hsv.shape[0] * hsv.shape[1]) or 1.0

        red = cv2.inRange(hsv, np.array((0, 100, 60), np.uint8), np.array((10, 255, 255), np.uint8))
        red |= cv2.inRange(
            hsv, np.array((168, 100, 60), np.uint8), np.array((180, 255, 255), np.uint8)
        )
        blue = cv2.inRange(
            hsv, np.array((100, 120, 60), np.uint8), np.array((130, 255, 255), np.uint8)
        )
        yellow = cv2.inRange(
            hsv, np.array((20, 110, 110), np.uint8), np.array((32, 255, 255), np.uint8)
        )

        red_ratio = float(np.count_nonzero(red)) / total
        blue_ratio = float(np.count_nonzero(blue)) / total
        yellow_ratio = float(np.count_nonzero(yellow)) / total

        vertices = self._dominant_shape(red | blue | yellow)

        # Octagon + heavy red = stop. This is the one shape/colour combination
        # specific enough to name outright.
        if vertices >= 7 and red_ratio > 0.35:
            return "stop", None, 0.85
        if vertices == 3 and (yellow_ratio > 0.20 or red_ratio > 0.20):
            return "warning", None, 0.7
        if red_ratio > 0.25 and vertices >= 5:
            # Circular red border: prohibitory family (includes speed limits),
            # but the value is unreadable without a classifier.
            return "prohibitory", None, 0.65
        if blue_ratio > 0.30:
            return "informational", None, 0.6

        return "unknown", None, 0.5

    @staticmethod
    def _dominant_shape(mask: np.ndarray) -> int:
        """Approximate vertex count of the largest contour in ``mask``."""
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0
        largest = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(largest, True)
        if perimeter <= 0:
            return 0
        return len(cv2.approxPolyDP(largest, 0.03 * perimeter, True))

    def _classify_with_model(  # pragma: no cover - needs ml extras
        self, crop: np.ndarray
    ) -> tuple[str, str | None, float] | None:
        """Run the optional torchscript classifier over a sign crop."""
        try:
            import torch

            from ml.traffic_signs.labels import GTSRB_LABELS

            resized = cv2.resize(crop, (48, 48)).astype(np.float32) / 255.0
            tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                logits = self._classifier(tensor)  # type: ignore[misc]
                probabilities = torch.softmax(logits, dim=1)[0]
            index = int(torch.argmax(probabilities))
            confidence = float(probabilities[index])

            label = GTSRB_LABELS.get(index)
            if label is None or confidence < 0.5:
                return "unknown", None, 0.5
            return label.sign_type, label.value, confidence
        except Exception:
            return None


def annotate_detections_with_signs(
    detections: list[Detection], signs: list[SignDetection]
) -> None:
    """Copy recognised sign/light state back onto the source detections.

    Matching is by box geometry, so overlapping signs are never cross-assigned.
    """
    for sign in signs:
        for det in detections:
            if det.bbox is sign.bbox or _same_box(det.bbox, sign.bbox):
                if sign.light_state is not TrafficLightState.UNKNOWN:
                    det.attributes["light_state"] = sign.light_state.value
                if sign.sign_type != "unknown":
                    det.attributes["sign_type"] = sign.sign_type
                if sign.value is not None:
                    det.attributes["value"] = sign.value
                break


def _same_box(a: BBox, b: BBox, tolerance: float = 0.5) -> bool:
    return (
        abs(a.x1 - b.x1) <= tolerance
        and abs(a.y1 - b.y1) <= tolerance
        and abs(a.x2 - b.x2) <= tolerance
        and abs(a.y2 - b.y2) <= tolerance
    )
