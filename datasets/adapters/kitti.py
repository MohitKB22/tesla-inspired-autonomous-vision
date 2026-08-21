"""KITTI 2D object detection adapter.

Expected layout::

    <root>/
      training/
        image_2/000000.png ...
        label_2/000000.txt ...
      testing/
        image_2/...

KITTI's ``training`` directory is conventionally split into train/val by index
lists; this adapter accepts ``train``, ``val`` (both read ``training/``, split
deterministically) and ``test``.

License: CC BY-NC-SA 3.0 - non-commercial. Not redistributed here.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from datasets.adapters.base import DatasetAdapter, DatasetSample, parse_kitti_style_label

#: KITTI class names -> platform taxonomy. 'DontCare' is intentionally absent.
KITTI_CLASS_MAP: dict[str, str] = {
    "Car": "car",
    "Van": "car",
    "Truck": "truck",
    "Pedestrian": "pedestrian",
    "Person_sitting": "pedestrian",
    "Cyclist": "bicycle",
    "Tram": "bus",
}


class KittiAdapter(DatasetAdapter):
    """Reads KITTI's ``image_2`` / ``label_2`` object-detection layout."""

    name = "kitti"
    license = "CC BY-NC-SA 3.0 (non-commercial)"
    url = "https://www.cvlibs.net/datasets/kitti/"
    supports = {
        "detection": True,
        "lanes": False,   # KITTI road/lane is a separate benchmark download
        "depth": True,    # via the separate depth completion/prediction sets
        "tracking": True, # via the separate tracking benchmark
        "signs": False,   # KITTI has no traffic-sign class
    }

    #: Every Nth sample goes to val, matching the common 50/50 KITTI convention.
    VAL_STRIDE = 2

    def validate_layout(self) -> bool:
        if not self.root or not self.root.is_dir():
            return False
        return (self.root / "training" / "image_2").is_dir()

    def splits(self) -> list[str]:
        if not self.validate_layout():
            return []
        splits = ["train", "val"]
        if (self.root / "testing" / "image_2").is_dir():  # type: ignore[union-attr]
            splits.append("test")
        return splits

    def _image_dir(self, split: str) -> Path:
        if self.root is None:
            raise FileNotFoundError("KITTI root is not configured")
        subdir = "testing" if split == "test" else "training"
        return self.root / subdir / "image_2"

    def _label_dir(self, split: str) -> Path | None:
        if self.root is None or split == "test":
            return None  # the test split ships without public labels
        return self.root / "training" / "label_2"

    def iter_samples(
        self, split: str = "val", limit: int | None = None
    ) -> Iterator[DatasetSample]:
        image_dir = self._image_dir(split)
        if not image_dir.is_dir():
            raise FileNotFoundError(
                f"KITTI images not found at {image_dir}. {self.setup_hint()}"
            )
        label_dir = self._label_dir(split)

        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in (".png", ".jpg"))

        yielded = 0
        for index, image_path in enumerate(images):
            # Deterministic train/val partition over the shared training set.
            if split == "val" and index % self.VAL_STRIDE != 0:
                continue
            if split == "train" and index % self.VAL_STRIDE == 0:
                continue

            detections = []
            if label_dir is not None:
                label_path = label_dir / f"{image_path.stem}.txt"
                if label_path.exists():
                    with label_path.open("r", encoding="utf-8") as handle:
                        for line in handle:
                            detection = parse_kitti_style_label(
                                line, KITTI_CLASS_MAP, frame_id=index
                            )
                            if detection is not None:
                                detections.append(detection)

            yield DatasetSample(
                image_path=image_path,
                detections=detections,
                sequence_id="kitti",
                frame_index=index,
                metadata={"split": split, "stem": image_path.stem},
            )

            yielded += 1
            if limit is not None and yielded >= limit:
                return
