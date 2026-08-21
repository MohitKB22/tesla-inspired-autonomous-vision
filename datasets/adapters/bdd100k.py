"""BDD100K adapter.

Expected layout::

    <root>/
      images/100k/{train,val,test}/*.jpg
      labels/det_20/det_{train,val}.json      (detection)
      labels/lane/masks/{train,val}/*.png     (lane masks, optional)

BDD100K is the most useful public set for this platform: it is dashcam footage
with vehicles, pedestrians, traffic lights *and* traffic signs, across day/night
and weather - which is exactly where the classical backends fall down.

The detection labels are a single large JSON array. It is streamed with
``json.load`` once and indexed by filename; for the 70k-image train split that
costs a few hundred MB of RAM, so ``val`` is the sensible default for evaluation.

License: BDD100K License (research use). Not redistributed here.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from datasets.adapters.base import DatasetAdapter, DatasetSample
from ml.types import BBox, Detection

logger = logging.getLogger(__name__)

#: BDD100K category names -> platform taxonomy.
BDD_CLASS_MAP: dict[str, str] = {
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "person": "pedestrian",
    "rider": "pedestrian",
    "bike": "bicycle",
    "bicycle": "bicycle",
    "motor": "motorcycle",
    "motorcycle": "motorcycle",
    "traffic light": "traffic_light",
    "traffic sign": "traffic_sign",
}


class Bdd100kAdapter(DatasetAdapter):
    """Reads BDD100K detection labels and images."""

    name = "bdd100k"
    license = "BDD100K License (research use)"
    url = "https://bdd-data.berkeley.edu/"
    supports = {
        "detection": True,
        "lanes": True,
        "depth": False,
        "tracking": True,   # via the MOT subset
        "signs": True,
    }

    def __init__(self, root: str | Path | None = None, **options: Any) -> None:
        super().__init__(root, **options)
        self._label_index: dict[str, list[dict[str, Any]]] | None = None
        self._indexed_split: str | None = None

    def validate_layout(self) -> bool:
        if not self.root or not self.root.is_dir():
            return False
        return (self.root / "images" / "100k").is_dir()

    def splits(self) -> list[str]:
        if not self.validate_layout():
            return []
        base = self.root / "images" / "100k"  # type: ignore[union-attr]
        return [d.name for d in sorted(base.iterdir()) if d.is_dir()]

    def _image_dir(self, split: str) -> Path:
        if self.root is None:
            raise FileNotFoundError("BDD100K root is not configured")
        return self.root / "images" / "100k" / split

    def _label_file(self, split: str) -> Path | None:
        if self.root is None:
            return None
        candidates = [
            self.root / "labels" / "det_20" / f"det_{split}.json",
            self.root / "labels" / f"bdd100k_labels_images_{split}.json",
        ]
        return next((p for p in candidates if p.exists()), None)

    def _load_labels(self, split: str) -> dict[str, list[dict[str, Any]]]:
        """Index labels by image filename, caching per split."""
        if self._label_index is not None and self._indexed_split == split:
            return self._label_index

        label_file = self._label_file(split)
        if label_file is None:
            logger.warning("no BDD100K label file found for split '%s'", split)
            self._label_index, self._indexed_split = {}, split
            return self._label_index

        try:
            with label_file.open("r", encoding="utf-8") as handle:
                records = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("failed to read %s: %s", label_file, exc)
            self._label_index, self._indexed_split = {}, split
            return self._label_index

        index: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            name = record.get("name")
            if name:
                index[name] = record.get("labels") or []

        self._label_index, self._indexed_split = index, split
        logger.info("indexed %d BDD100K label records for split '%s'", len(index), split)
        return index

    @staticmethod
    def _to_detections(labels: list[dict[str, Any]], frame_id: int) -> list[Detection]:
        detections: list[Detection] = []
        for label in labels:
            category = str(label.get("category", "")).lower()
            mapped = BDD_CLASS_MAP.get(category)
            box = label.get("box2d")
            if mapped is None or not box:
                continue
            try:
                bbox = BBox(
                    float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
                )
            except (KeyError, TypeError, ValueError):
                continue

            attributes = dict(label.get("attributes") or {})
            # BDD encodes traffic-light colour as an attribute, which maps
            # directly onto the platform's light_state field.
            if mapped == "traffic_light":
                colour = str(attributes.get("trafficLightColor", "none")).lower()
                attributes["light_state"] = colour if colour in ("red", "yellow", "green") else "unknown"

            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=1.0,
                    class_name=mapped,
                    frame_id=frame_id,
                    attributes=attributes,
                )
            )
        return detections

    def iter_samples(
        self, split: str = "val", limit: int | None = None
    ) -> Iterator[DatasetSample]:
        image_dir = self._image_dir(split)
        if not image_dir.is_dir():
            raise FileNotFoundError(
                f"BDD100K images not found at {image_dir}. {self.setup_hint()}"
            )

        labels = self._load_labels(split)
        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))

        for index, image_path in enumerate(images):
            if limit is not None and index >= limit:
                return
            yield DatasetSample(
                image_path=image_path,
                detections=self._to_detections(labels.get(image_path.name, []), index),
                sequence_id="bdd100k",
                frame_index=index,
                metadata={"split": split, "name": image_path.name},
            )
