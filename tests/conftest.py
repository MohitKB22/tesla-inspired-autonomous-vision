"""Shared pytest fixtures.

The repository root is added to ``sys.path`` here so tests can import ``ml``,
``inference``, ``datasets``, ``evaluation`` and the backend ``app`` package
without requiring an editable install first - which keeps a fresh clone one
``pytest`` away from running.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "apps" / "backend"
for path in (REPO_ROOT, BACKEND_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ml.types import BBox, DepthEstimate, Detection, LaneResult, Track  # noqa: E402


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded generator so every test is reproducible."""
    return np.random.default_rng(1234)


@pytest.fixture
def blank_frame() -> np.ndarray:
    """A plain mid-grey BGR frame."""
    return np.full((384, 640, 3), 90, dtype=np.uint8)


@pytest.fixture
def road_frame() -> np.ndarray:
    """A synthetic road scene with two white lane markings and one dark car.

    Built by hand rather than loaded from disk so lane and detection tests do not
    depend on the sample video having been generated.
    """
    import cv2

    frame = np.zeros((384, 640, 3), dtype=np.uint8)
    frame[:176, :] = (150, 120, 80)      # sky
    frame[176:, :] = (60, 60, 62)        # road

    # Converging lane markings.
    cv2.line(frame, (120, 384), (280, 190), (240, 240, 240), 6)
    cv2.line(frame, (520, 384), (360, 190), (240, 240, 240), 6)

    # A dark vehicle sitting on the road surface.
    cv2.rectangle(frame, (290, 250), (360, 300), (30, 30, 35), -1)
    return frame


@pytest.fixture
def sample_detections() -> list[Detection]:
    """A small, deterministic detection set."""
    return [
        Detection(BBox(100, 200, 180, 260), 0.92, "car", frame_id=1, timestamp=0.04),
        Detection(BBox(300, 210, 340, 300), 0.81, "pedestrian", frame_id=1, timestamp=0.04),
        Detection(BBox(420, 190, 520, 265), 0.65, "truck", frame_id=1, timestamp=0.04),
    ]


@pytest.fixture
def confirmed_track() -> Track:
    """A confirmed, closing track dead ahead with usable depth."""
    return Track(
        track_id=1,
        class_name="car",
        bbox=BBox(280, 200, 360, 300),
        confidence=0.9,
        age=12,
        hits=12,
        confirmed=True,
        depth=DepthEstimate(distance_m=10.0, metric=False, quality=0.8, method="geometric"),
        velocity_mps=-6.0,
    )


@pytest.fixture
def empty_lanes() -> LaneResult:
    return LaneResult(degraded=True, reason="test fixture: no lanes")


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    """Render a very short clip for video-source tests."""
    import cv2

    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 192))
    if not writer.isOpened():
        pytest.skip("no mp4v encoder available in this OpenCV build")
    try:
        for index in range(20):
            frame = np.full((192, 320, 3), 70, dtype=np.uint8)
            cv2.rectangle(frame, (40 + index * 4, 90), (90 + index * 4, 130), (200, 60, 60), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.fixture
def corrupt_video(tmp_path: Path) -> Path:
    """A file with a video extension that contains garbage."""
    path = tmp_path / "corrupt.mp4"
    path.write_bytes(b"\x00\x01\x02not a video at all\xff" * 64)
    return path


@pytest.fixture
def empty_video(tmp_path: Path) -> Path:
    path = tmp_path / "empty.mp4"
    path.write_bytes(b"")
    return path
