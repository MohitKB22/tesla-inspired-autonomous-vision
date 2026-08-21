"""Dataset configuration and adapters.

**No dataset is redistributed with this repository.** Each adapter reads a root
directory that you point at your own licensed copy. Licenses, download URLs and
expected directory layouts are recorded in ``datasets/configs/*.yaml`` and in
``docs/dataset-guide.md``.

Note: this package shadows the PyPI ``datasets`` package (HuggingFace) inside
this repository. That is intentional - the platform specification requires this
directory name - and the platform does not depend on the HuggingFace library. If
you add it later, import it before adding the repo root to ``sys.path``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

from datasets.adapters import ADAPTER_REGISTRY, DatasetAdapter, get_adapter_class

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parent / "configs"

__all__ = [
    "ADAPTER_REGISTRY",
    "CONFIG_DIR",
    "DatasetAdapter",
    "available_datasets",
    "build_adapter",
    "list_dataset_configs",
    "load_dataset_config",
]


def list_dataset_configs() -> list[str]:
    """Names of every dataset config shipped in ``datasets/configs``."""
    if not CONFIG_DIR.is_dir():
        return []
    return sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))


def load_dataset_config(name: str) -> dict[str, Any]:
    """Read one dataset config file."""
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"no dataset config '{name}'. Available: {list_dataset_configs()}"
        )
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def _resolve_root(raw_root: str | None, dataset_root: str | Path | None) -> Path | None:
    """Expand a configured root, honouring ``${AVP_DATASET_ROOT}``.

    Supports the single substitution the config files actually use, rather than
    a general templating language - fewer surprises, nothing executable.
    """
    if not raw_root:
        return None

    base = str(dataset_root or os.environ.get("AVP_DATASET_ROOT", "./datasets/local"))
    expanded = raw_root.replace("${AVP_DATASET_ROOT}", base).replace(
        "$AVP_DATASET_ROOT", base
    )
    return Path(os.path.expandvars(expanded)).expanduser()


def build_adapter(
    name: str,
    *,
    dataset_root: str | Path | None = None,
    root_override: str | Path | None = None,
) -> DatasetAdapter:
    """Construct an adapter from its YAML config.

    ``root_override`` wins over the config's ``root``, which itself may
    interpolate ``${AVP_DATASET_ROOT}``.
    """
    config = load_dataset_config(name)
    adapter_name = str(config.get("adapter", name))
    adapter_class = get_adapter_class(adapter_name)

    root = (
        Path(root_override).expanduser()
        if root_override
        else _resolve_root(config.get("root"), dataset_root)
    )

    options = dict(config.get("options") or {})
    return adapter_class(root=root, **options)


def available_datasets(dataset_root: str | Path | None = None) -> list[dict[str, Any]]:
    """Describe every configured dataset and whether its files are present."""
    results: list[dict[str, Any]] = []
    for name in list_dataset_configs():
        try:
            adapter = build_adapter(name, dataset_root=dataset_root)
            info = adapter.info().to_dict()
        except (KeyError, FileNotFoundError, ValueError) as exc:
            logger.warning("could not build adapter for '%s': %s", name, exc)
            info = {
                "name": name,
                "adapter": "unavailable",
                "available": False,
                "license": "unknown",
                "url": "",
                "root": None,
                "splits": [],
                "supports": {},
                "setup_hint": str(exc),
            }
        results.append(info)
    return results
