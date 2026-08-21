"""CULane / TuSimple lane-detection adapters.

**CULane** layout::

    <root>/
      driver_23_30frame/.../*.jpg
      driver_23_30frame/.../*.lines.txt     (one line per lane: x1 y1 x2 y2 ...)
      list/{train,val,test}.txt

**TuSimple** layout::

    <root>/
      clips/...
      label_data_*.json                      (h_samples + lanes arrays)

Both provide lane *support points* rather than masks, which is exactly the form
:mod:`ml.lanes.fitting` consumes - so lane evaluation compares like with like.

Licenses: CULane CC BY-NC 4.0; TuSimple annotations Apache-2.0. Neither is
redistributed here.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from datasets.adapters.base import DatasetAdapter, DatasetSample

logger = logging.getLogger(__name__)


class CulaneAdapter(DatasetAdapter):
    """Reads CULane images and ``.lines.txt`` lane annotations."""

    name = "culane"
    license = "CC BY-NC 4.0 (non-commercial)"
    url = "https://xingangpan.github.io/projects/CULane.html"
    supports = {
        "detection": False,
        "lanes": True,
        "depth": False,
        "tracking": False,
        "signs": False,
    }

    def validate_layout(self) -> bool:
        if not self.root or not self.root.is_dir():
            return False
        return (self.root / "list").is_dir() or any(
            p.name.startswith("driver_") for p in self.root.iterdir() if p.is_dir()
        )

    def splits(self) -> list[str]:
        if not self.root or not (self.root / "list").is_dir():
            return []
        return sorted(p.stem for p in (self.root / "list").glob("*.txt"))

    @staticmethod
    def _parse_lines_file(path: Path) -> list[list[tuple[float, float]]]:
        """Parse ``x1 y1 x2 y2 ...`` per line into point lists."""
        lanes: list[list[tuple[float, float]]] = []
        try:
            with path.open("r", encoding="utf-8") as handle:
                for raw in handle:
                    values = raw.split()
                    if len(values) < 4:
                        continue
                    points: list[tuple[float, float]] = []
                    for i in range(0, len(values) - 1, 2):
                        try:
                            x, y = float(values[i]), float(values[i + 1])
                        except ValueError:
                            continue
                        # CULane marks absent points with negative x.
                        if x >= 0:
                            points.append((x, y))
                    if len(points) >= 2:
                        lanes.append(points)
        except OSError as exc:
            logger.warning("could not read lane file %s: %s", path, exc)
        return lanes

    def iter_samples(
        self, split: str = "val", limit: int | None = None
    ) -> Iterator[DatasetSample]:
        if self.root is None:
            raise FileNotFoundError("CULane root is not configured")

        list_file = self.root / "list" / f"{split}.txt"
        if list_file.exists():
            with list_file.open("r", encoding="utf-8") as handle:
                relative_paths = [line.split()[0].lstrip("/") for line in handle if line.strip()]
            image_paths = [self.root / rel for rel in relative_paths]
        else:
            logger.warning("no CULane list file at %s; scanning directories", list_file)
            image_paths = sorted(self.root.rglob("*.jpg"))

        for index, image_path in enumerate(image_paths):
            if limit is not None and index >= limit:
                return
            if not image_path.exists():
                continue
            lane_file = image_path.with_suffix("").with_suffix(".lines.txt")
            if not lane_file.exists():
                lane_file = Path(str(image_path.with_suffix("")) + ".lines.txt")

            yield DatasetSample(
                image_path=image_path,
                lanes=self._parse_lines_file(lane_file) if lane_file.exists() else [],
                sequence_id=image_path.parent.name,
                frame_index=index,
                metadata={"split": split},
            )


class TuSimpleAdapter(DatasetAdapter):
    """Reads TuSimple lane annotations (``h_samples`` + per-lane x arrays)."""

    name = "tusimple"
    license = "Apache-2.0 (annotations)"
    url = "https://github.com/TuSimple/tusimple-benchmark"
    supports = {
        "detection": False,
        "lanes": True,
        "depth": False,
        "tracking": False,
        "signs": False,
    }

    def validate_layout(self) -> bool:
        if not self.root or not self.root.is_dir():
            return False
        return (self.root / "clips").is_dir() or any(self.root.glob("label_data_*.json"))

    def splits(self) -> list[str]:
        return ["train", "val"] if self.validate_layout() else []

    def iter_samples(
        self, split: str = "val", limit: int | None = None
    ) -> Iterator[DatasetSample]:
        if self.root is None:
            raise FileNotFoundError("TuSimple root is not configured")

        label_files = sorted(self.root.glob("label_data_*.json"))
        if not label_files:
            raise FileNotFoundError(
                f"no TuSimple label_data_*.json found in {self.root}. {self.setup_hint()}"
            )

        emitted = 0
        for label_file in label_files:
            with label_file.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    image_path = self.root / record.get("raw_file", "")
                    if not image_path.exists():
                        continue

                    h_samples = record.get("h_samples") or []
                    lanes: list[list[tuple[float, float]]] = []
                    for xs in record.get("lanes") or []:
                        points = [
                            (float(x), float(y))
                            for x, y in zip(xs, h_samples, strict=False)
                            if x >= 0  # -2 marks "no lane point at this row"
                        ]
                        if len(points) >= 2:
                            lanes.append(points)

                    yield DatasetSample(
                        image_path=image_path,
                        lanes=lanes,
                        sequence_id=image_path.parent.name,
                        frame_index=emitted,
                        metadata={"split": split, "raw_file": record.get("raw_file")},
                    )

                    emitted += 1
                    if limit is not None and emitted >= limit:
                        return
