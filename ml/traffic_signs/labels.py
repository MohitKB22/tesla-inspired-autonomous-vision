"""GTSRB class-index -> platform label mapping.

Used only when an optional trained sign classifier is configured. The mapping is
kept as data (not logic) so a differently-ordered checkpoint can be supported by
swapping this table rather than editing the recogniser.

Reference: German Traffic Sign Recognition Benchmark, 43 classes.
https://benchmark.ini.rub.de/gtsrb_dataset.html  (CC0 1.0)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SignLabel:
    """A recognised sign: coarse family plus an optional readable value."""

    sign_type: str
    value: str | None = None
    description: str = ""


#: Coarse families used across the platform.
SIGN_TYPES: tuple[str, ...] = (
    "stop",
    "speed_limit",
    "prohibitory",
    "warning",
    "informational",
    "mandatory",
    "derestriction",
    "unknown",
)

GTSRB_LABELS: dict[int, SignLabel] = {
    0: SignLabel("speed_limit", "20", "Speed limit 20 km/h"),
    1: SignLabel("speed_limit", "30", "Speed limit 30 km/h"),
    2: SignLabel("speed_limit", "50", "Speed limit 50 km/h"),
    3: SignLabel("speed_limit", "60", "Speed limit 60 km/h"),
    4: SignLabel("speed_limit", "70", "Speed limit 70 km/h"),
    5: SignLabel("speed_limit", "80", "Speed limit 80 km/h"),
    6: SignLabel("derestriction", "80", "End of speed limit 80 km/h"),
    7: SignLabel("speed_limit", "100", "Speed limit 100 km/h"),
    8: SignLabel("speed_limit", "120", "Speed limit 120 km/h"),
    9: SignLabel("prohibitory", None, "No overtaking"),
    10: SignLabel("prohibitory", None, "No overtaking for trucks"),
    11: SignLabel("warning", None, "Priority at next intersection"),
    12: SignLabel("informational", None, "Priority road"),
    13: SignLabel("mandatory", None, "Give way"),
    14: SignLabel("stop", None, "Stop"),
    15: SignLabel("prohibitory", None, "No vehicles"),
    16: SignLabel("prohibitory", None, "No trucks"),
    17: SignLabel("prohibitory", None, "No entry"),
    18: SignLabel("warning", None, "General caution"),
    19: SignLabel("warning", None, "Dangerous curve left"),
    20: SignLabel("warning", None, "Dangerous curve right"),
    21: SignLabel("warning", None, "Double curve"),
    22: SignLabel("warning", None, "Bumpy road"),
    23: SignLabel("warning", None, "Slippery road"),
    24: SignLabel("warning", None, "Road narrows on the right"),
    25: SignLabel("warning", None, "Road work"),
    26: SignLabel("warning", None, "Traffic signals"),
    27: SignLabel("warning", None, "Pedestrians"),
    28: SignLabel("warning", None, "Children crossing"),
    29: SignLabel("warning", None, "Bicycles crossing"),
    30: SignLabel("warning", None, "Beware of ice/snow"),
    31: SignLabel("warning", None, "Wild animals crossing"),
    32: SignLabel("derestriction", None, "End of all speed and overtaking limits"),
    33: SignLabel("mandatory", None, "Turn right ahead"),
    34: SignLabel("mandatory", None, "Turn left ahead"),
    35: SignLabel("mandatory", None, "Ahead only"),
    36: SignLabel("mandatory", None, "Go straight or right"),
    37: SignLabel("mandatory", None, "Go straight or left"),
    38: SignLabel("mandatory", None, "Keep right"),
    39: SignLabel("mandatory", None, "Keep left"),
    40: SignLabel("mandatory", None, "Roundabout mandatory"),
    41: SignLabel("derestriction", None, "End of no overtaking"),
    42: SignLabel("derestriction", None, "End of no overtaking for trucks"),
}

#: Traffic-light state labels, kept here so datasets can remap them.
LIGHT_STATES: tuple[str, ...] = ("red", "yellow", "green", "unknown")


def label_for(index: int) -> SignLabel:
    """Look up a GTSRB index, returning an explicit unknown for out-of-range ids."""
    return GTSRB_LABELS.get(index, SignLabel("unknown", None, "Unrecognised class index"))
