"""MiDaS monocular depth backend (optional).

MiDaS predicts *relative inverse depth* (disparity), not metres. Two objects can
be correctly ordered while both values are meaningless as distances. Turning that
into a usable distance therefore requires an alignment step::

    distance ~= 1 / (a * disparity + b)

``a`` and ``b`` are recovered per frame by least squares against the geometric
estimator's per-object distances. This is the standard scale-and-shift alignment
used in the MiDaS literature, and it means the neural backend inherits the
geometric backend's calibration status: **if the camera is uncalibrated, the
aligned output is still not metric**, and ``metric=False`` is propagated.

What MiDaS buys over pure geometry is robustness - it does not depend on class
height priors, truncation, or the flat-road assumption - so it refines the
ordering while geometry supplies the scale.

``torch`` is imported lazily; this module is importable without the ML extras.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from ml.base import DepthEstimator, ModelInfo, ModelUnavailableError
from ml.depth.geometric import DepthConfig, GeometricDepthEstimator
from ml.types import DepthEstimate, Detection

logger = logging.getLogger(__name__)


class MidasDepthEstimator(DepthEstimator):
    """Neural relative-depth backend aligned to geometric distances."""

    def __init__(
        self,
        config: DepthConfig | None = None,
        *,
        weights_path: str | Path | None = None,
        device: str = "cpu",
        input_size: int = 256,
        lazy: bool = True,
    ) -> None:
        self.config = config or DepthConfig()
        self.weights_path = Path(weights_path) if weights_path else None
        self.requested_device = device
        self.resolved_device = "cpu"
        self.input_size = input_size
        self._model: Any | None = None
        self._error: str | None = None
        self._warmed_up = False
        #: Supplies the scale reference and the fallback path.
        self._geometric = GeometricDepthEstimator(self.config)
        self._smoothed: dict[str, float] = {}
        if not lazy:
            self.load()

    # ------------------------------------------------------------------ info

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name=self.weights_path.name if self.weights_path else "midas_small",
            stage="depth",
            backend="midas",
            version="1.0.0",
            available=self._error is None,
            device=self.resolved_device,
            weights_path=str(self.weights_path) if self.weights_path else None,
            error=self._error,
            warmed_up=self._warmed_up,
            limitations=[
                "Predicts RELATIVE inverse depth. Absolute distances come from "
                "per-frame alignment against the geometric estimator.",
                "metric=false whenever the camera is uncalibrated, regardless of "
                "how confident the network is.",
                "Alignment needs at least two detections with usable geometry; "
                "with fewer, the estimator falls back to pure geometry.",
                "Noticeably slower than geometry on CPU - the CPU profile "
                "selects the geometric backend for that reason.",
                "Trained on general scenes; thin structures and reflective "
                "surfaces (wet road, glass) are unreliable.",
            ],
        )

    def reset(self) -> None:
        self._smoothed.clear()
        self._geometric.reset()

    # ------------------------------------------------------------------ load

    def load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import torch
        except ImportError as exc:
            self._error = f"torch not installed ({exc})"
            raise ModelUnavailableError(
                "depth", self._error, 'install the optional extras: pip install -e ".[ml]"'
            ) from exc

        if self.requested_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("cuda requested for depth but unavailable; using cpu")
            self.resolved_device = "cpu"
        else:
            self.resolved_device = self.requested_device

        if self.weights_path is None or not self.weights_path.exists():
            self._error = f"weights not found at {self.weights_path}"
            raise ModelUnavailableError(
                "depth",
                self._error,
                "run: python scripts/download_models.py --depth midas_small",
            )

        try:
            model = torch.jit.load(str(self.weights_path), map_location=self.resolved_device)
            model.eval()
        except Exception as exc:
            self._error = f"failed to load depth checkpoint: {exc}"
            raise ModelUnavailableError(
                "depth", self._error, "re-download the checkpoint; it may be corrupted"
            ) from exc

        self._model = model
        self._error = None
        logger.info("loaded MiDaS depth model on %s", self.resolved_device)
        return model

    def warmup(self) -> None:
        model = self.load()
        import torch

        dummy = torch.zeros((1, 3, self.input_size, self.input_size), device=self.resolved_device)
        with torch.no_grad():
            model(dummy)
        self._warmed_up = True

    def close(self) -> None:
        self._model = None
        try:
            import torch

            if self.resolved_device.startswith("cuda"):
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ------------------------------------------------------------ inference

    def _predict_disparity(self, frame: np.ndarray) -> np.ndarray:
        """Run the network and return a disparity map at frame resolution."""
        import cv2
        import torch

        model = self.load()
        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size)).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalised = (resized - mean) / std

        tensor = torch.from_numpy(normalised).permute(2, 0, 1).unsqueeze(0).to(self.resolved_device)
        with torch.no_grad():
            prediction = model(tensor)
        disparity = prediction.squeeze().detach().cpu().numpy()
        return cv2.resize(disparity, (width, height), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _box_disparity(disparity: np.ndarray, detection: Detection) -> float | None:
        """Robust disparity for one box: median of its central region.

        The central 50% is used because box edges straddle the background, and
        the median resists the outliers that survive that crop.
        """
        box = detection.bbox
        cx, cy = box.center
        half_w, half_h = box.width * 0.25, box.height * 0.25
        x1 = int(max(0, cx - half_w))
        x2 = int(min(disparity.shape[1], cx + half_w))
        y1 = int(max(0, cy - half_h))
        y2 = int(min(disparity.shape[0], cy + half_h))
        if x2 <= x1 or y2 <= y1:
            return None
        patch = disparity[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        value = float(np.median(patch))
        return value if np.isfinite(value) else None

    @staticmethod
    def _fit_scale_shift(
        disparities: list[float], distances: list[float]
    ) -> tuple[float, float] | None:
        """Least-squares fit of ``1/distance ~= a*disparity + b``.

        Returns ``None`` when the system is degenerate - fewer than two usable
        pairs, or no spread in disparity.
        """
        if len(disparities) < 2:
            return None
        d = np.asarray(disparities, dtype=np.float64)
        inverse = 1.0 / np.asarray(distances, dtype=np.float64)
        if float(np.ptp(d)) < 1e-6:
            return None
        try:
            a, b = np.polyfit(d, inverse, 1)
        except (np.linalg.LinAlgError, ValueError):
            return None
        if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
            return None  # inverse depth must increase with disparity
        return float(a), float(b)

    def estimate(self, frame: np.ndarray, detections: list[Detection]) -> list[DepthEstimate]:
        if not self.config.enabled or frame is None or frame.size == 0 or not detections:
            return [DepthEstimate(None, method="disabled") for _ in detections]

        geometric = self._geometric.estimate(frame, detections)

        try:
            disparity_map = self._predict_disparity(frame)
        except ModelUnavailableError:
            raise
        except Exception as exc:
            logger.warning("depth inference failed on this frame, using geometry: %s", exc)
            return geometric

        box_disparities = [self._box_disparity(disparity_map, d) for d in detections]

        # Build the alignment set from objects geometry is confident about.
        pairs = [
            (disp, est.distance_m)
            for disp, est in zip(box_disparities, geometric, strict=True)
            if disp is not None and est.distance_m is not None and est.quality >= 0.35
        ]
        fitted = self._fit_scale_shift([p[0] for p in pairs], [p[1] for p in pairs])

        if fitted is None:
            for est in geometric:
                est.method += "+midas-unaligned"
            return geometric

        a, b = fitted
        results: list[DepthEstimate] = []
        for index, (disp, geo) in enumerate(zip(box_disparities, geometric, strict=True)):
            if disp is None:
                results.append(geo)
                continue
            inverse = a * disp + b
            if inverse <= 1e-6:
                results.append(geo)
                continue

            distance = float(
                np.clip(1.0 / inverse, self.config.min_distance_m, self.config.max_distance_m)
            )

            key = str(index)
            smoothed = distance
            if self.config.smoothing > 0:
                previous = self._smoothed.get(key)
                if previous is not None:
                    smoothed = (
                        self.config.smoothing * previous
                        + (1.0 - self.config.smoothing) * distance
                    )
                self._smoothed[key] = smoothed

            # Neural depth is more robust than geometry, but the scale came from
            # geometry - so quality is lifted only modestly and the metric flag
            # is inherited, never upgraded.
            results.append(
                DepthEstimate(
                    distance_m=smoothed,
                    metric=self.config.is_calibrated,
                    quality=(
                        float(np.clip(geo.quality * 0.6 + 0.4, 0.0, 1.0))
                        if geo.quality > 0
                        else 0.45
                    ),
                    method=(
                        "midas-aligned"
                        if self.config.is_calibrated
                        else "midas-aligned-uncalibrated"
                    ),
                    raw_distance_m=distance,
                )
            )

        return results
