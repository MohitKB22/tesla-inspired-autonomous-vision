"""Ultralytics YOLO detector backend (optional).

``torch`` and ``ultralytics`` are imported lazily inside :meth:`_load` so this
module stays importable - and unit-testable - on machines without the ML extras.
If the weights or the libraries are missing the backend raises
:class:`ModelUnavailableError` with the exact command needed to fix it. It never
returns fabricated detections.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from ml.base import ModelInfo, ModelUnavailableError
from ml.detection.base import BaseDetector, DetectionConfig
from ml.types import BBox, Detection

logger = logging.getLogger(__name__)

#: COCO class id -> platform taxonomy. Unmapped COCO classes are ignored.
COCO_TO_PLATFORM: dict[int, str] = {
    0: "pedestrian",     # person
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic_light",
    11: "traffic_sign",  # COCO "stop sign"
}


class YoloDetector(BaseDetector):
    """Detector backed by an Ultralytics YOLO checkpoint."""

    def __init__(
        self,
        config: DetectionConfig | None = None,
        *,
        weights_path: str | Path | None = None,
        device: str = "cpu",
        lazy: bool = True,
    ) -> None:
        super().__init__(config)
        self.weights_path = Path(weights_path or self.config.weights_path or "yolov8n.pt")
        self.requested_device = device
        self.resolved_device = "cpu"
        self._model: Any | None = None
        self._error: str | None = None
        self._warmed_up = False
        self._class_names: dict[int, str] = {}
        if not lazy:
            self.load()

    # ------------------------------------------------------------------ info

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name=self.weights_path.name,
            stage="detection",
            backend="ultralytics",
            version=self._package_version(),
            available=self._model is not None or self._error is None,
            device=self.resolved_device,
            weights_path=str(self.weights_path),
            error=self._error,
            warmed_up=self._warmed_up,
            limitations=[
                "Trained on COCO, not on driving-specific data - expect a domain "
                "gap on dashcam footage (small/distant objects, night, rain).",
                "COCO has no general 'traffic sign' class; only 'stop sign' maps "
                "to traffic_sign. Use a GTSDB-finetuned checkpoint for full "
                "sign coverage.",
                "Traffic-light *state* is not predicted by COCO weights; the "
                "sign recogniser stage determines it from pixels.",
            ],
        )

    @staticmethod
    def _package_version() -> str:
        try:
            import ultralytics

            return str(getattr(ultralytics, "__version__", "unknown"))
        except ImportError:
            return "not-installed"

    # ------------------------------------------------------------------ load

    def _resolve_device(self, torch_module: Any) -> str:
        """Resolve the requested device, degrading to CPU with a warning."""
        if self.requested_device.startswith("cuda"):
            if torch_module.cuda.is_available():
                return self.requested_device
            logger.warning(
                "cuda requested but torch.cuda.is_available() is False; "
                "falling back to cpu. Check driver/toolkit installation."
            )
            return "cpu"
        return "cpu"

    def load(self) -> Any:
        """Load the checkpoint, raising a remediable error on failure."""
        if self._model is not None:
            return self._model

        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            self._error = f"ultralytics/torch not installed ({exc})"
            raise ModelUnavailableError(
                "detection",
                self._error,
                'install the optional extras: pip install -e ".[ml]"',
            ) from exc

        if not self.weights_path.exists():
            self._error = f"weights not found at {self.weights_path}"
            raise ModelUnavailableError(
                "detection",
                self._error,
                "run: python scripts/download_models.py --detector yolov8n",
            )

        self.resolved_device = self._resolve_device(torch)

        try:
            model = YOLO(str(self.weights_path))
            model.to(self.resolved_device)
        except Exception as exc:
            self._error = f"failed to load checkpoint: {exc}"
            raise ModelUnavailableError(
                "detection",
                self._error,
                "verify the file is a valid YOLO checkpoint and not corrupted",
            ) from exc

        names = getattr(model, "names", {}) or {}
        self._class_names = {int(k): str(v) for k, v in names.items()}
        self._model = model
        self._error = None
        logger.info("loaded YOLO detector %s on %s", self.weights_path, self.resolved_device)
        return model

    def warmup(self) -> None:
        """Run one throwaway inference so the first real frame isn't an outlier."""
        model = self.load()
        blank = np.zeros((self.config.input_height, self.config.input_width, 3), dtype=np.uint8)
        model.predict(blank, verbose=False, device=self.resolved_device)
        self._warmed_up = True

    def close(self) -> None:
        self._model = None
        try:
            import torch

            if self.resolved_device.startswith("cuda"):
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ------------------------------------------------------------- inference

    def _map_class(self, class_id: int) -> str | None:
        """Map a model class id to the platform taxonomy."""
        if class_id in COCO_TO_PLATFORM:
            return COCO_TO_PLATFORM[class_id]
        # A finetuned checkpoint may already use platform names directly.
        name = self._class_names.get(class_id, "").lower().replace(" ", "_")
        aliases = {"person": "pedestrian", "stop_sign": "traffic_sign", "motorbike": "motorcycle"}
        name = aliases.get(name, name)
        return name if name in self.config.classes else None

    def detect(
        self, frame: np.ndarray, frame_id: int = 0, timestamp: float = 0.0
    ) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        model = self.load()
        height, width = frame.shape[:2]

        results = model.predict(
            frame,
            conf=self.config.conf_threshold,
            iou=self.config.iou_threshold,
            max_det=self.config.max_detections,
            device=self.resolved_device,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(xyxy, confs, classes, strict=False):
                class_name = self._map_class(int(cls_id))
                if class_name is None:
                    continue
                detections.append(
                    Detection(
                        bbox=BBox.from_list(box.tolist()),
                        confidence=float(conf),
                        class_name=class_name,
                        attributes={"source": "yolo", "coco_id": int(cls_id)},
                    )
                )

        # Ultralytics already applies NMS; postprocess still enforces the class
        # allowlist, frame clipping, duplicate merging and the detection cap.
        return self.postprocess(detections, width, height, frame_id, timestamp)
