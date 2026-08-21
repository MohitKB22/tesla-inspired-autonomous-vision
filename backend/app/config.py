"""Application settings.

Precedence, highest first:

1. ``AVP_*`` environment variables (and ``.env``)
2. the selected YAML profile (``configs/<AVP_CONFIG_PROFILE>.yaml``)
3. ``configs/default.yaml``
4. the field defaults below

Nothing here requires a secret. ``redacted_dict`` exists so ``GET /api/config``
can expose the effective configuration for debugging without ever leaking a
value that might be sensitive in someone's deployment.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

#: Repository root: apps/backend/app/config.py -> ../../..
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs"

#: Keys never echoed back by the config endpoint, whatever their value.
SENSITIVE_KEYS = frozenset({"api_key", "secret", "token", "password", "credentials"})


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_prefix="AVP_",
        env_file=(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- application ------------------------------------------------------
    app_name: str = "Autonomous Vision Platform"
    env: Literal["development", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    config_profile: str = ""

    # --- server -----------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    request_timeout_seconds: float = 120.0

    # --- inference --------------------------------------------------------
    inference_mode: Literal["real", "classical", "demo"] = "classical"
    strict_models: bool = False
    device: Literal["cpu", "cuda"] = "cpu"
    input_width: int = 640
    input_height: int = 384
    frame_skip: int = 0
    max_queue_size: int = 32
    target_fps: int = 30
    max_concurrent_jobs: int = 2
    job_timeout_seconds: float = 1800.0

    # --- models -----------------------------------------------------------
    model_dir: str = "./models"
    detector_weights: str = "yolov8n.pt"
    depth_weights: str = "midas_small.pt"
    sign_weights: str = ""
    depth_backend: Literal["auto", "midas", "geometric", "none"] = "auto"

    # --- detection --------------------------------------------------------
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    max_detections: int = 100
    class_filter: str = ""

    # --- depth / calibration ---------------------------------------------
    camera_focal_px: float | None = None
    camera_height_m: float = 1.5
    depth_smoothing: float = 0.6

    # --- risk -------------------------------------------------------------
    risk_ttc_high: float = 1.8
    risk_ttc_medium: float = 3.5
    risk_min_track_age: int = 3
    risk_ego_path_width_m: float = 2.2

    # --- uploads / security ----------------------------------------------
    upload_dir: str = "./.uploads"
    max_upload_mb: int = 200
    allowed_video_ext: str = ".mp4,.avi,.mov,.mkv,.webm"
    allowed_image_ext: str = ".jpg,.jpeg,.png,.bmp,.webp"

    # --- datasets ---------------------------------------------------------
    dataset_root: str = "./datasets/local"
    sample_dir: str = "./datasets/sample"

    # ------------------------------------------------------------ validators

    @field_validator("conf_threshold", "iou_threshold")
    @classmethod
    def _unit_interval(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("must be between 0 and 1")
        return value

    @field_validator("input_width", "input_height")
    @classmethod
    def _min_resolution(cls, value: int) -> int:
        if value < 32:
            raise ValueError("must be at least 32 pixels")
        return value

    @field_validator("max_upload_mb")
    @classmethod
    def _positive_upload(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be at least 1 MB")
        return value

    @field_validator("camera_focal_px", mode="before")
    @classmethod
    def _blank_focal_is_none(cls, value: Any) -> Any:
        # An unset env var arrives as "" - that means "uncalibrated", not 0.
        if value in ("", "null", "none", None):
            return None
        return value

    # ------------------------------------------------------------- derived

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def class_filter_tuple(self) -> tuple[str, ...]:
        return tuple(c.strip() for c in self.class_filter.split(",") if c.strip())

    @property
    def video_extensions(self) -> frozenset[str]:
        return frozenset(
            e.strip().lower() for e in self.allowed_video_ext.split(",") if e.strip()
        )

    @property
    def image_extensions(self) -> frozenset[str]:
        return frozenset(
            e.strip().lower() for e in self.allowed_image_ext.split(",") if e.strip()
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def resolve(self, value: str) -> Path:
        """Resolve a possibly-relative configured path against the repo root."""
        path = Path(value).expanduser()
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def upload_path(self) -> Path:
        return self.resolve(self.upload_dir)

    @property
    def sample_path(self) -> Path:
        return self.resolve(self.sample_dir)

    @property
    def dataset_path(self) -> Path:
        return self.resolve(self.dataset_root)

    @property
    def model_path(self) -> Path:
        return self.resolve(self.model_dir)

    # ---------------------------------------------------------- yaml merge

    def pipeline_settings(self) -> dict[str, Any]:
        """Merge YAML profiles with env overrides into the pipeline's shape."""
        merged = _load_yaml(CONFIG_DIR / "default.yaml")
        if self.config_profile:
            profile_path = CONFIG_DIR / f"{self.config_profile}.yaml"
            if profile_path.exists():
                merged = _deep_merge(merged, _load_yaml(profile_path))
            else:
                logger.warning(
                    "config profile '%s' not found at %s; using defaults",
                    self.config_profile, profile_path,
                )

        # Environment variables win over everything.
        overrides: dict[str, Any] = {
            "model_dir": str(self.model_path),
            "detector_weights": self.detector_weights or None,
            "depth_weights": self.depth_weights or None,
            "inference": {
                "mode": self.inference_mode,
                "strict_models": self.strict_models,
                "device": self.device,
                "input_width": self.input_width,
                "input_height": self.input_height,
                "frame_skip": self.frame_skip,
                "max_queue_size": self.max_queue_size,
                "target_fps": self.target_fps,
                "max_concurrent_jobs": self.max_concurrent_jobs,
                "job_timeout_seconds": self.job_timeout_seconds,
            },
            "detection": {
                "conf_threshold": self.conf_threshold,
                "iou_threshold": self.iou_threshold,
                "max_detections": self.max_detections,
                "class_filter": list(self.class_filter_tuple),
            },
            "depth": {
                "backend": self.depth_backend,
                "camera_focal_px": self.camera_focal_px,
                "camera_height_m": self.camera_height_m,
                "smoothing": self.depth_smoothing,
            },
            "traffic_signs": {"weights": self.sign_weights or None},
            "risk": {
                "ttc_high_seconds": self.risk_ttc_high,
                "ttc_medium_seconds": self.risk_ttc_medium,
                "min_track_age_frames": self.risk_min_track_age,
                "ego_path_width_m": self.risk_ego_path_width_m,
            },
        }
        return _deep_merge(merged, overrides)

    def redacted_dict(self) -> dict[str, Any]:
        """Settings safe to expose over HTTP."""
        data = self.model_dump()
        for key in list(data):
            if any(marker in key.lower() for marker in SENSITIVE_KEYS):
                data[key] = "***redacted***"
        data["disclaimer"] = "Research / Simulation Only - Not for Real-World Driving"
        data["calibrated"] = self.camera_focal_px is not None
        return data


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file, tolerating absence but not corruption."""
    if not path.exists():
        logger.warning("config file not found: %s", path)
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base``.

    ``None`` values in ``override`` are ignored so an unset environment variable
    never erases a YAML value.
    """
    result = dict(base)
    for key, value in override.items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton (FastAPI dependency-friendly)."""
    return Settings()
