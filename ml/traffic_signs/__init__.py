"""Traffic sign and traffic light recognition stage.

The recogniser refines boxes produced by the detector; it does not localise signs
itself. Its contract is deliberately conservative - it returns ``unknown`` rather
than a low-confidence guess, because a wrong traffic-light state is worse than a
missing one.
"""

from __future__ import annotations

from ml.base import SignRecognizer
from ml.traffic_signs.labels import GTSRB_LABELS, LIGHT_STATES, SIGN_TYPES, SignLabel, label_for
from ml.traffic_signs.recognizer import (
    ColourShapeSignRecognizer,
    SignConfig,
    annotate_detections_with_signs,
)
from ml.types import InferenceMode

__all__ = [
    "GTSRB_LABELS",
    "LIGHT_STATES",
    "SIGN_TYPES",
    "ColourShapeSignRecognizer",
    "SignConfig",
    "SignLabel",
    "SignRecognizer",
    "annotate_detections_with_signs",
    "build_sign_recognizer",
    "label_for",
]


def build_sign_recognizer(
    mode: InferenceMode | str = InferenceMode.CLASSICAL,
    config: SignConfig | None = None,
    **_: object,
) -> SignRecognizer:
    """Construct the sign recogniser for an execution mode.

    All modes use :class:`ColourShapeSignRecognizer`. In ``real`` mode it will
    additionally load a trained classifier if ``config.classifier_weights``
    points at one; if that load fails the recogniser still works from colour and
    shape and reports the failure through ``GET /api/models``.
    """
    mode = InferenceMode(mode) if isinstance(mode, str) else mode
    return ColourShapeSignRecognizer(config)
