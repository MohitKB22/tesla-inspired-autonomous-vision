"""Dataset adapter interface.

An adapter maps a public dataset's on-disk layout onto the platform's taxonomy.
No dataset is redistributed with this repository - each adapter reads a root
directory you point at your own licensed copy, configured in
``datasets/configs/<name>.yaml``.

Adapters are deliberately lazy and tolerant: they report what they *can* provide
(``supports``) and whether the configured root actually exists (``available``),
so ``GET /api/datasets`` can show honest setup state instead of failing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ml.types import BBox, Detection


@dataclass
class DatasetSample:
    """One annotated frame from a dataset."""

    image_path: Path
    #: Ground-truth detections, empty when the split has no labels.
    detections: list[Detection] = field(default_factory=list)
    #: Lane support points in image coordinates, grouped per boundary.
    lanes: list[list[tuple[float, float]]] = field(default_factory=list)
    #: Per-pixel depth in metres, when the dataset provides it.
    depth_path: Path | None = None
    #: Frame identity within a sequence, for tracking metrics.
    sequence_id: str = ""
    frame_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetInfo:
    """Descriptive metadata surfaced by ``GET /api/datasets``."""

    name: str
    adapter: str
    license: str
    url: str
    root: Path | None
    available: bool
    splits: list[str] = field(default_factory=list)
    supports: dict[str, bool] = field(default_factory=dict)
    setup_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "adapter": self.adapter,
            "license": self.license,
            "url": self.url,
            "root": str(self.root) if self.root else None,
            "available": self.available,
            "splits": self.splits,
            "supports": self.supports,
            "setup_hint": self.setup_hint,
        }


class DatasetAdapter(ABC):
    """Base class for all dataset adapters."""

    #: Short identifier used in config files and API responses.
    name: str = "dataset"
    #: License of the dataset itself - never granted by this repository.
    license: str = "see dataset website"
    url: str = ""
    #: Which annotation types this adapter can produce.
    supports: dict[str, bool] = {
        "detection": False,
        "lanes": False,
        "depth": False,
        "tracking": False,
        "signs": False,
    }

    def __init__(self, root: str | Path | None = None, **options: Any) -> None:
        self.root = Path(root).expanduser() if root else None
        self.options = options

    # ------------------------------------------------------------- metadata

    @property
    def available(self) -> bool:
        """True when the configured root exists and looks like this dataset."""
        return bool(self.root and self.root.is_dir() and self.validate_layout())

    def validate_layout(self) -> bool:
        """Cheap structural check. Override for dataset-specific verification."""
        return self.root is not None and self.root.is_dir()

    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name=self.name,
            adapter=type(self).__name__,
            license=self.license,
            url=self.url,
            root=self.root,
            available=self.available,
            splits=self.splits(),
            supports=dict(self.supports),
            setup_hint=None if self.available else self.setup_hint(),
        )

    def setup_hint(self) -> str:
        return (
            f"Download {self.name} from {self.url} and set its path in "
            f"datasets/configs/{self.name}.yaml (or AVP_DATASET_ROOT). "
            "This repository does not redistribute dataset files."
        )

    def splits(self) -> list[str]:
        """Available splits. Default assumes train/val when the root exists."""
        if not self.root or not self.root.is_dir():
            return []
        return [d.name for d in sorted(self.root.iterdir()) if d.is_dir()][:10]

    # -------------------------------------------------------------- samples

    @abstractmethod
    def iter_samples(self, split: str = "val", limit: int | None = None) -> Iterator[DatasetSample]:
        """Yield annotated samples from a split."""

    def count(self, split: str = "val") -> int:
        """Number of samples in a split. Override when a cheap count exists."""
        return sum(1 for _ in self.iter_samples(split))


def parse_kitti_style_label(
    line: str,
    class_map: dict[str, str],
    *,
    frame_id: int = 0,
) -> Detection | None:
    """Parse one KITTI-format label line.

    Format: ``type truncated occluded alpha x1 y1 x2 y2 h w l x y z ry``.
    Returns ``None`` for classes outside ``class_map`` (including 'DontCare'),
    which callers should skip rather than treat as background.
    """
    parts = line.strip().split()
    if len(parts) < 8:
        return None

    raw_class = parts[0]
    mapped = class_map.get(raw_class)
    if mapped is None:
        return None

    try:
        x1, y1, x2, y2 = (float(parts[i]) for i in range(4, 8))
        truncated = float(parts[1])
        occluded = int(float(parts[2]))
    except (ValueError, IndexError):
        return None

    return Detection(
        bbox=BBox(x1, y1, x2, y2),
        confidence=1.0,  # ground truth
        class_name=mapped,
        frame_id=frame_id,
        attributes={
            "truncated": truncated,
            "occluded": occluded,
            "source_class": raw_class,
        },
    )
