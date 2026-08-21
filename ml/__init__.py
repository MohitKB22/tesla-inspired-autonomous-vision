"""Machine-learning components for the Autonomous Vision Platform.

RESEARCH / SIMULATION ONLY - NOT FOR REAL-WORLD DRIVING.

Every stage of the perception stack is defined here as an abstract interface with
one or more interchangeable backends:

* ``ml.detection``     - object detection (YOLO / classical / demo)
* ``ml.lanes``         - lane detection and polynomial fitting
* ``ml.traffic_signs`` - traffic sign and traffic light recognition
* ``ml.depth``         - monocular depth / distance estimation
* ``ml.tracking``      - multi-object tracking with persistent IDs
* ``ml.risk``          - transparent collision-risk heuristic

The package depends only on ``numpy`` and ``opencv-python-headless``. Neural
backends import ``torch``/``ultralytics`` lazily so the platform stays importable
and testable on machines without the optional ML extras installed.
"""

from ml.types import (
    BBox,
    DepthEstimate,
    Detection,
    FrameEvent,
    LaneLine,
    LaneResult,
    RiskAssessment,
    RiskLevel,
    SignDetection,
    Track,
)

__all__ = [
    "DISCLAIMER",
    "SUPPORTED_CLASSES",
    "BBox",
    "DepthEstimate",
    "Detection",
    "FrameEvent",
    "LaneLine",
    "LaneResult",
    "RiskAssessment",
    "RiskLevel",
    "SignDetection",
    "Track",
]

#: Minimum class taxonomy required by the platform specification.
SUPPORTED_CLASSES: tuple[str, ...] = (
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_light",
    "traffic_sign",
)

DISCLAIMER = "Research / Simulation Only - Not for Real-World Driving"
