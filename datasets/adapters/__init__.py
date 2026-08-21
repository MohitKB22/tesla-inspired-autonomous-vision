"""Dataset adapter registry.

Adapters are looked up by name and constructed from ``datasets/configs/*.yaml``,
so adding a dataset means adding one adapter class plus one YAML file - no
changes to the API or evaluation code.
"""

from __future__ import annotations

from datasets.adapters.base import DatasetAdapter, DatasetInfo, DatasetSample
from datasets.adapters.bdd100k import BDD_CLASS_MAP, Bdd100kAdapter
from datasets.adapters.culane import CulaneAdapter, TuSimpleAdapter
from datasets.adapters.folder import FolderAdapter
from datasets.adapters.gtsrb import GtsdbAdapter, GtsrbAdapter
from datasets.adapters.kitti import KITTI_CLASS_MAP, KittiAdapter

__all__ = [
    "ADAPTER_REGISTRY",
    "BDD_CLASS_MAP",
    "KITTI_CLASS_MAP",
    "Bdd100kAdapter",
    "CulaneAdapter",
    "DatasetAdapter",
    "DatasetInfo",
    "DatasetSample",
    "FolderAdapter",
    "GtsdbAdapter",
    "GtsrbAdapter",
    "KittiAdapter",
    "TuSimpleAdapter",
    "get_adapter_class",
]

#: name -> adapter class.
ADAPTER_REGISTRY: dict[str, type[DatasetAdapter]] = {
    "kitti": KittiAdapter,
    "bdd100k": Bdd100kAdapter,
    "culane": CulaneAdapter,
    "tusimple": TuSimpleAdapter,
    "gtsrb": GtsrbAdapter,
    "gtsdb": GtsdbAdapter,
    "folder": FolderAdapter,
}


def get_adapter_class(name: str) -> type[DatasetAdapter]:
    """Look up an adapter class by name, with a helpful error when unknown."""
    key = name.strip().lower()
    if key not in ADAPTER_REGISTRY:
        raise KeyError(
            f"unknown dataset adapter '{name}'. Available: {sorted(ADAPTER_REGISTRY)}"
        )
    return ADAPTER_REGISTRY[key]
