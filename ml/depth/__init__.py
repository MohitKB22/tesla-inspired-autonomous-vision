"""Monocular depth / distance estimation stage.

Backends
--------
``geometric``  Pinhole geometry + class-height priors. Always available, fast.
``midas``      Neural relative depth, scale-aligned to geometry. Needs ml extras.
``none``       Explicitly unavailable - reports ``None``, never 0.

Calibration is the single most important thing to understand here: **without a
configured focal length nothing this stage produces is metric.** Every estimate
carries ``metric`` and ``quality`` so the API and UI can label it as an estimate
rather than a measurement.
"""

from __future__ import annotations

import logging

from ml.base import DepthEstimator, ModelUnavailableError
from ml.depth.geometric import (
    DEFAULT_CLASS_HEIGHTS_M,
    DepthConfig,
    GeometricDepthEstimator,
    NullDepthEstimator,
)
from ml.depth.midas import MidasDepthEstimator
from ml.types import InferenceMode

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_CLASS_HEIGHTS_M",
    "DepthConfig",
    "DepthEstimator",
    "GeometricDepthEstimator",
    "MidasDepthEstimator",
    "NullDepthEstimator",
    "build_depth_estimator",
]


def build_depth_estimator(
    mode: InferenceMode | str = InferenceMode.CLASSICAL,
    config: DepthConfig | None = None,
    *,
    backend: str = "auto",
    weights_path: str | None = None,
    device: str = "cpu",
    strict: bool = False,
) -> DepthEstimator:
    """Construct the depth estimator.

    ``backend`` resolution:

    * ``none`` -> :class:`NullDepthEstimator`
    * ``geometric`` -> :class:`GeometricDepthEstimator`
    * ``midas`` -> :class:`MidasDepthEstimator`, or an error/fallback if the
      extras or weights are missing
    * ``auto`` -> MiDaS in ``real`` mode when weights are present, otherwise
      geometric

    A degraded selection is logged and reported through ``GET /api/models``; it
    is never hidden.
    """
    mode = InferenceMode(mode) if isinstance(mode, str) else mode
    config = config or DepthConfig()

    if not config.enabled or backend == "none":
        return NullDepthEstimator()

    if backend == "geometric":
        return GeometricDepthEstimator(config)

    wants_neural = backend == "midas" or (backend == "auto" and mode is InferenceMode.REAL)
    if not wants_neural:
        return GeometricDepthEstimator(config)

    estimator = MidasDepthEstimator(config, weights_path=weights_path, device=device, lazy=True)
    try:
        estimator.load()  # validate eagerly so failures surface at startup
        return estimator
    except ModelUnavailableError as exc:
        if strict:
            raise
        logger.warning("depth backend '%s' unavailable, using geometric: %s", backend, exc)
        fallback = GeometricDepthEstimator(config)
        fallback.mark_degraded(backend, str(exc))
        return fallback
