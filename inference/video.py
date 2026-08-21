"""Frame sources: video files, image sequences and single images.

Two things this module is careful about:

* **Memory.** Frames are yielded one at a time from an open capture. A long video
  is never decoded into a list. Combined with the bounded queue in
  :mod:`inference.jobs`, memory stays flat regardless of clip length.
* **Resource release.** ``cv2.VideoCapture`` holds an OS file handle. Every source
  is a context manager and also releases in ``__del__`` as a backstop, so a
  crashed job cannot leak handles.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"})


class VideoSourceError(RuntimeError):
    """Raised when a source cannot be opened or is unusable."""


@dataclass
class SourceInfo:
    """Metadata probed from a source before processing starts."""

    kind: str                 # "video" | "images" | "image"
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "duration_seconds": round(self.duration_seconds, 3),
        }


@dataclass
class Frame:
    """One decoded frame with its position in the stream."""

    index: int
    timestamp: float
    image: np.ndarray


class FrameSource(ABC):
    """Iterable source of frames."""

    @abstractmethod
    def info(self) -> SourceInfo:
        """Metadata about the source."""

    @abstractmethod
    def frames(self) -> Iterator[Frame]:
        """Yield frames in order. Must be safe to call once per instance."""

    @abstractmethod
    def release(self) -> None:
        """Release any OS resources."""

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    def __del__(self) -> None:  # pragma: no cover - GC-timing dependent
        with contextlib.suppress(Exception):
            self.release()


class VideoFileSource(FrameSource):
    """Frames decoded from a video container.

    **Thread safety.** ``cv2.VideoCapture`` is not thread-safe, and this class is
    used across threads by design: the job worker drives :meth:`frames` inside an
    executor thread while the event loop may call :meth:`release` on shutdown or
    cancellation. Calling ``release()`` while a ``read()`` is in flight deadlocks
    inside OpenCV. A lock serialises every capture operation, and a ``_released``
    flag stops the generator from touching a capture that has been torn down.
    """

    def __init__(self, path: str | Path, *, max_frames: int | None = None) -> None:
        self.path = Path(path)
        self.max_frames = max_frames
        self._capture: cv2.VideoCapture | None = None
        self._info: SourceInfo | None = None
        self._lock = threading.RLock()
        self._released = False

        if not self.path.exists():
            raise VideoSourceError(f"video not found: {self.path}")
        if self.path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise VideoSourceError(
                f"unsupported video extension '{self.path.suffix}'; "
                f"supported: {sorted(VIDEO_EXTENSIONS)}"
            )
        if self.path.stat().st_size == 0:
            raise VideoSourceError(f"video file is empty: {self.path}")

    def _open(self) -> cv2.VideoCapture:
        with self._lock:
            if self._released:
                raise VideoSourceError(f"source already released: {self.path}")
            if self._capture is not None and self._capture.isOpened():
                return self._capture
            capture = cv2.VideoCapture(str(self.path))
            if not capture.isOpened():
                capture.release()
                raise VideoSourceError(
                    f"could not open video: {self.path} "
                    "(corrupted file, or the codec is unavailable in this OpenCV build)"
                )
            self._capture = capture
            return capture

    def info(self) -> SourceInfo:
        if self._info is not None:
            return self._info

        capture = self._open()
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        # Container metadata is frequently wrong or absent - sanity-check it
        # rather than trusting it into a divide-by-zero later.
        if not (0 < fps < 1000):
            logger.warning("implausible fps %.3f in %s; assuming 30", fps, self.path)
            fps = 30.0
        if count < 0:
            count = 0
        if width <= 0 or height <= 0:
            # Fall back to probing a real frame.
            ok, frame = capture.read()
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if not ok or frame is None:
                raise VideoSourceError(f"video contains no decodable frames: {self.path}")
            height, width = frame.shape[:2]

        self._info = SourceInfo(
            kind="video",
            path=str(self.path),
            width=width,
            height=height,
            fps=fps,
            frame_count=count,
            duration_seconds=count / fps if fps > 0 else 0.0,
        )
        return self._info

    def _read_one(self, index: int, fps: float) -> Frame | None:
        """Read a single frame under the lock.

        Returning ``None`` means "no frame this time" - either the capture was
        released from another thread, or the packet failed to decode. Holding the
        lock across the read *and* the timestamp query keeps both consistent and
        prevents a concurrent ``release()`` from pulling the capture out from
        underneath either call.
        """
        with self._lock:
            if self._released or self._capture is None:
                return None
            ok, image = self._capture.read()
            if not ok or image is None:
                return None
            position_ms = self._capture.get(cv2.CAP_PROP_POS_MSEC)

        # Prefer the container's own timestamp; fall back to index/fps.
        timestamp = (
            position_ms / 1000.0
            if position_ms and position_ms > 0
            else index / fps if fps > 0 else float(index)
        )
        return Frame(index=index, timestamp=timestamp, image=image)

    def frames(self) -> Iterator[Frame]:
        capture = self._open()
        with self._lock:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        fps = self.info().fps
        index = 0
        consecutive_failures = 0

        try:
            while True:
                if self.max_frames is not None and index >= self.max_frames:
                    break
                if self._released:
                    break

                frame = self._read_one(index, fps)
                if frame is None:
                    if self._released:
                        break
                    # Tolerate a few isolated bad frames before giving up: a
                    # single corrupt packet should not truncate the whole clip.
                    consecutive_failures += 1
                    if consecutive_failures >= 5:
                        break
                    index += 1
                    continue

                consecutive_failures = 0
                yield frame
                index += 1
        finally:
            self.release()

    def release(self) -> None:
        """Release the capture. Idempotent and safe to call from any thread.

        Blocks until any in-flight read completes, rather than tearing the
        capture down mid-call - which is what deadlocks OpenCV.
        """
        with self._lock:
            self._released = True
            if self._capture is not None:
                self._capture.release()
                self._capture = None


class ImageSequenceSource(FrameSource):
    """Frames read from a directory of images, in sorted filename order."""

    def __init__(
        self, directory: str | Path, *, fps: float = 10.0, max_frames: int | None = None
    ) -> None:
        self.directory = Path(directory)
        self.fps = fps if fps > 0 else 10.0
        self.max_frames = max_frames

        if not self.directory.is_dir():
            raise VideoSourceError(f"not a directory: {self.directory}")

        self.paths = sorted(
            p for p in self.directory.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.paths:
            raise VideoSourceError(
                f"no images found in {self.directory} "
                f"(supported: {sorted(IMAGE_EXTENSIONS)})"
            )
        if max_frames is not None:
            self.paths = self.paths[:max_frames]
        self._info: SourceInfo | None = None

    def info(self) -> SourceInfo:
        if self._info is not None:
            return self._info
        first = cv2.imread(str(self.paths[0]))
        if first is None:
            raise VideoSourceError(f"could not decode first image: {self.paths[0]}")
        height, width = first.shape[:2]
        self._info = SourceInfo(
            kind="images",
            path=str(self.directory),
            width=width,
            height=height,
            fps=self.fps,
            frame_count=len(self.paths),
            duration_seconds=len(self.paths) / self.fps,
        )
        return self._info

    def frames(self) -> Iterator[Frame]:
        for index, path in enumerate(self.paths):
            image = cv2.imread(str(path))
            if image is None:
                logger.warning("skipping undecodable image: %s", path)
                continue
            yield Frame(index=index, timestamp=index / self.fps, image=image)

    def release(self) -> None:
        return None


class SingleImageSource(FrameSource):
    """A single still image, presented as a one-frame stream."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise VideoSourceError(f"image not found: {self.path}")
        if self.path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise VideoSourceError(f"unsupported image extension '{self.path.suffix}'")
        self._image: np.ndarray | None = None

    def _read(self) -> np.ndarray:
        if self._image is None:
            image = cv2.imread(str(self.path))
            if image is None:
                raise VideoSourceError(
                    f"could not decode image: {self.path} (corrupted or unsupported format)"
                )
            self._image = image
        return self._image

    def info(self) -> SourceInfo:
        image = self._read()
        height, width = image.shape[:2]
        return SourceInfo(
            kind="image",
            path=str(self.path),
            width=width,
            height=height,
            fps=1.0,
            frame_count=1,
            duration_seconds=0.0,
        )

    def frames(self) -> Iterator[Frame]:
        yield Frame(index=0, timestamp=0.0, image=self._read())

    def release(self) -> None:
        self._image = None


def open_source(
    path: str | Path, *, fps: float = 10.0, max_frames: int | None = None
) -> FrameSource:
    """Open the right :class:`FrameSource` for a path.

    Dispatches on directory vs file, then on extension. Raises
    :class:`VideoSourceError` with an actionable message for anything else.
    """
    path = Path(path)
    if path.is_dir():
        return ImageSequenceSource(path, fps=fps, max_frames=max_frames)
    suffix = path.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        return VideoFileSource(path, max_frames=max_frames)
    if suffix in IMAGE_EXTENSIONS:
        return SingleImageSource(path)
    raise VideoSourceError(
        f"unsupported input '{path.name}'. Supported video: "
        f"{sorted(VIDEO_EXTENSIONS)}; images: {sorted(IMAGE_EXTENSIONS)}"
    )


def decode_image_bytes(payload: bytes) -> np.ndarray:
    """Decode raw image bytes (e.g. an upload) into a BGR array."""
    if not payload:
        raise VideoSourceError("empty image payload")
    buffer = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise VideoSourceError("could not decode image bytes (unsupported or corrupted format)")
    return image
