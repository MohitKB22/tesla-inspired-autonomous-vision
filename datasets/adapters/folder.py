"""Generic folder adapters.

``FolderAdapter`` reads any directory of images, with optional YOLO-format
labels alongside them. It is the escape hatch for datasets without a dedicated
adapter (Cityscapes, Mapillary Vistas, your own recordings) and the mechanism
behind the bundled sample data.

Optional YOLO label layout::

    <root>/images/*.jpg
    <root>/labels/*.txt      # class_id cx cy w h  (normalised 0-1)
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from datasets.adapters.base import DatasetAdapter, DatasetSample
from ml import SUPPORTED_CLASSES
from ml.types import BBox, Detection

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm", ".tiff")


class FolderAdapter(DatasetAdapter):
    """Images in a directory, with optional YOLO-format labels."""

    name = "folder"
    license = "depends on the source data - check before use"
    url = ""
    supports = {
        "detection": True,   # only when labels are present
        "lanes": False,
        "depth": False,
        "tracking": False,
        "signs": False,
    }

    def __init__(self, root: str | Path | None = None, **options: Any) -> None:
        super().__init__(root, **options)
        self.class_names: tuple[str, ...] = tuple(
            options.get("class_names") or SUPPORTED_CLASSES
        )
        self.recursive: bool = bool(options.get("recursive", True))

    def validate_layout(self) -> bool:
        if not self.root or not self.root.is_dir():
            return False
        return any(self._iter_images())

    def splits(self) -> list[str]:
        if not self.root or not self.root.is_dir():
            return []
        subdirs = [d.name for d in sorted(self.root.iterdir()) if d.is_dir()]
        return subdirs or ["all"]

    def _iter_images(self, split: str | None = None) -> Iterator[Path]:
        if self.root is None:
            return
        base = self.root
        if split and split != "all" and (self.root / split).is_dir():
            base = self.root / split
        if (base / "images").is_dir():
            base = base / "images"

        paths = base.rglob("*") if self.recursive else base.iterdir()
        for path in sorted(paths):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                yield path

    def _label_path(self, image_path: Path) -> Path | None:
        """Find a YOLO label file matching an image, if one exists."""
        candidates = [
            image_path.with_suffix(".txt"),
            image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
        ]
        return next((p for p in candidates if p.exists()), None)

    def _parse_yolo(
        self, label_path: Path, width: int, height: int, frame_id: int
    ) -> list[Detection]:
        """Parse normalised YOLO rows into absolute-pixel detections."""
        detections: list[Detection] = []
        try:
            with label_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        class_id = int(float(parts[0]))
                        cx, cy, bw, bh = (float(v) for v in parts[1:5])
                    except ValueError:
                        continue
                    if not 0 <= class_id < len(self.class_names):
                        continue
                    detections.append(
                        Detection(
                            bbox=BBox(
                                (cx - bw / 2) * width,
                                (cy - bh / 2) * height,
                                (cx + bw / 2) * width,
                                (cy + bh / 2) * height,
                            ),
                            confidence=1.0,
                            class_name=self.class_names[class_id],
                            class_id=class_id,
                            frame_id=frame_id,
                        )
                    )
        except OSError as exc:
            logger.warning("could not read label file %s: %s", label_path, exc)
        return detections

    def iter_samples(
        self, split: str = "all", limit: int | None = None
    ) -> Iterator[DatasetSample]:
        if self.root is None or not self.root.is_dir():
            raise FileNotFoundError(
                f"folder dataset root not found: {self.root}. {self.setup_hint()}"
            )

        for index, image_path in enumerate(self._iter_images(split)):
            if limit is not None and index >= limit:
                return

            detections: list[Detection] = []
            label_path = self._label_path(image_path)
            if label_path is not None:
                # Only decode the image when there are labels to scale.
                import cv2

                image = cv2.imread(str(image_path))
                if image is not None:
                    height, width = image.shape[:2]
                    detections = self._parse_yolo(label_path, width, height, index)

            yield DatasetSample(
                image_path=image_path,
                detections=detections,
                sequence_id=image_path.parent.name,
                frame_index=index,
                metadata={"split": split, "labelled": label_path is not None},
            )

    def setup_hint(self) -> str:
        return (
            "Point this adapter at any directory of images. Optional YOLO labels "
            "go in a sibling 'labels/' directory with matching filenames."
        )
