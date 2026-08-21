"""GTSRB / GTSDB traffic-sign adapters.

**GTSRB** (recognition) is a classification set: one cropped sign per image,
organised into 43 numbered class directories. It is used to train or evaluate the
optional sign classifier, not the detector.

**GTSDB** (detection) is a detection set: full frames with a ``gt.txt`` of
``filename;x1;y1;x2;y2;class_id`` rows.

Both are CC0 - public domain - but are still not redistributed here, to keep the
repository small and the provenance clear.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterator

from datasets.adapters.base import DatasetAdapter, DatasetSample
from ml.traffic_signs.labels import label_for
from ml.types import BBox, Detection

logger = logging.getLogger(__name__)


class GtsrbAdapter(DatasetAdapter):
    """Reads GTSRB classification crops (``<root>/<class_id>/*.ppm``)."""

    name = "gtsrb"
    license = "CC0 1.0 (public domain)"
    url = "https://benchmark.ini.rub.de/gtsrb_dataset.html"
    supports = {
        "detection": False,
        "lanes": False,
        "depth": False,
        "tracking": False,
        "signs": True,
    }

    IMAGE_SUFFIXES = (".ppm", ".png", ".jpg", ".jpeg")

    def validate_layout(self) -> bool:
        if not self.root or not self.root.is_dir():
            return False
        # Class directories are numeric.
        return any(p.is_dir() and p.name.isdigit() for p in self.root.iterdir())

    def splits(self) -> list[str]:
        return ["train", "test"] if self.validate_layout() else []

    def iter_samples(
        self, split: str = "train", limit: int | None = None
    ) -> Iterator[DatasetSample]:
        if self.root is None:
            raise FileNotFoundError("GTSRB root is not configured")

        class_dirs = sorted(
            (p for p in self.root.iterdir() if p.is_dir() and p.name.isdigit()),
            key=lambda p: int(p.name),
        )
        if not class_dirs:
            raise FileNotFoundError(
                f"no numeric class directories in {self.root}. {self.setup_hint()}"
            )

        emitted = 0
        for class_dir in class_dirs:
            class_id = int(class_dir.name)
            label = label_for(class_id)
            images = sorted(
                p for p in class_dir.iterdir() if p.suffix.lower() in self.IMAGE_SUFFIXES
            )
            for image_path in images:
                # The whole crop is the sign, so the box is the full image.
                # Width/height are unknown without decoding; -1 signals
                # "full frame" to the evaluator, which reads the real size.
                yield DatasetSample(
                    image_path=image_path,
                    detections=[
                        Detection(
                            bbox=BBox(0, 0, -1, -1),
                            confidence=1.0,
                            class_name="traffic_sign",
                            attributes={
                                "gtsrb_class_id": class_id,
                                "sign_type": label.sign_type,
                                "value": label.value,
                                "full_frame": True,
                            },
                        )
                    ],
                    sequence_id="gtsrb",
                    frame_index=emitted,
                    metadata={"split": split, "class_id": class_id},
                )
                emitted += 1
                if limit is not None and emitted >= limit:
                    return


class GtsdbAdapter(DatasetAdapter):
    """Reads GTSDB full-frame sign detection (``gt.txt``)."""

    name = "gtsdb"
    license = "CC0 1.0 (public domain)"
    url = "https://benchmark.ini.rub.de/gtsdb_dataset.html"
    supports = {
        "detection": True,
        "lanes": False,
        "depth": False,
        "tracking": False,
        "signs": True,
    }

    def validate_layout(self) -> bool:
        if not self.root or not self.root.is_dir():
            return False
        return (self.root / "gt.txt").exists()

    def splits(self) -> list[str]:
        return ["all"] if self.validate_layout() else []

    def iter_samples(
        self, split: str = "all", limit: int | None = None
    ) -> Iterator[DatasetSample]:
        if self.root is None:
            raise FileNotFoundError("GTSDB root is not configured")
        gt_file = self.root / "gt.txt"
        if not gt_file.exists():
            raise FileNotFoundError(f"missing {gt_file}. {self.setup_hint()}")

        by_image: dict[str, list[Detection]] = {}
        with gt_file.open("r", encoding="utf-8") as handle:
            for row in csv.reader(handle, delimiter=";"):
                if len(row) < 6:
                    continue
                filename = row[0]
                try:
                    x1, y1, x2, y2 = (float(v) for v in row[1:5])
                    class_id = int(row[5])
                except ValueError:
                    continue
                label = label_for(class_id)
                by_image.setdefault(filename, []).append(
                    Detection(
                        bbox=BBox(x1, y1, x2, y2),
                        confidence=1.0,
                        class_name="traffic_sign",
                        attributes={
                            "gtsdb_class_id": class_id,
                            "sign_type": label.sign_type,
                            "value": label.value,
                        },
                    )
                )

        for index, (filename, detections) in enumerate(sorted(by_image.items())):
            if limit is not None and index >= limit:
                return
            image_path = self.root / filename
            if not image_path.exists():
                continue
            yield DatasetSample(
                image_path=image_path,
                detections=detections,
                sequence_id="gtsdb",
                frame_index=index,
                metadata={"split": split},
            )
