"""Application state and dependency providers.

A single :class:`AppState` is built during startup and stored on ``app.state``.
Routers reach it through FastAPI dependencies, which keeps them free of module-
level globals and makes them trivial to test with an override.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from starlette.requests import HTTPConnection

from app.config import Settings, get_settings
from app.logging_config import get_logger
from inference.config import PipelineConfig, build_pipeline_config
from inference.jobs import JobManager

logger = get_logger(__name__)

VERSION = "1.0.0"


class AppState:
    """Long-lived objects shared across requests."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.version = VERSION
        self.pipeline_config: PipelineConfig = build_pipeline_config(
            settings.pipeline_settings()
        )
        self.job_manager = JobManager(
            self.pipeline_config,
            max_concurrent_jobs=settings.max_concurrent_jobs,
            max_queue_size=settings.max_queue_size,
            job_timeout_seconds=settings.job_timeout_seconds,
        )
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Create writable runtime directories up front.

        Doing this at startup means a permissions problem surfaces immediately
        with a clear log line, rather than as a confusing 500 on first upload.
        """
        for label, path in (
            ("uploads", self.settings.upload_path),
            ("samples", self.settings.sample_path),
            ("models", self.settings.model_path),
        ):
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("could not create %s directory %s: %s", label, path, exc)

    # ------------------------------------------------------------- helpers

    def sample_files(self) -> list[str]:
        """Names of bundled sample media available to start a job with."""
        sample_dir: Path = self.settings.sample_path
        if not sample_dir.is_dir():
            return []
        allowed = self.settings.video_extensions | self.settings.image_extensions
        return sorted(
            p.name for p in sample_dir.iterdir()
            if p.is_file() and p.suffix.lower() in allowed
        )

    def readiness(self) -> dict[str, Any]:
        """Assess whether the service can actually serve inference."""
        issues: list[str] = []
        try:
            infos = self.job_manager.shared_pipeline.model_info()
        except Exception as exc:
            return {
                "status": "not_ready",
                "mode": self.pipeline_config.mode.value,
                "device": self.pipeline_config.device,
                "stages_ready": 0,
                "stages_total": 6,
                "issues": [f"pipeline could not be constructed: {exc}"],
                "active_jobs": self.job_manager.active_job_count,
            }

        ready = 0
        for info in infos:
            if info.available:
                ready += 1
                if info.degraded_from:
                    issues.append(
                        f"{info.stage}: running '{info.backend}' instead of "
                        f"'{info.degraded_from}' ({info.degraded_reason})"
                    )
            else:
                issues.append(f"{info.stage}: {info.error or 'unavailable'}")

        if not self.sample_files():
            issues.append(
                "no sample media found; run `python scripts/make_sample_video.py`"
            )

        if ready < len(infos):
            status = "not_ready"
        elif issues:
            status = "degraded"
        else:
            status = "ready"

        return {
            "status": status,
            "mode": self.pipeline_config.mode.value,
            "device": self.pipeline_config.device,
            "stages_ready": ready,
            "stages_total": len(infos),
            "issues": issues,
            "active_jobs": self.job_manager.active_job_count,
        }

    async def shutdown(self) -> None:
        await self.job_manager.shutdown()


def get_state(connection: HTTPConnection) -> AppState:
    """FastAPI dependency returning the shared application state.

    Typed as :class:`HTTPConnection` rather than ``Request`` on purpose: it is
    the common base of ``Request`` and ``WebSocket``, so the same dependency
    works for both. Declaring ``Request`` here silently breaks every WebSocket
    route, because FastAPI cannot construct one for a WS scope.
    """
    state: AppState | None = getattr(connection.app.state, "app_state", None)
    if state is None:  # pragma: no cover - only if startup did not run
        state = AppState(get_settings())
        connection.app.state.app_state = state
    return state
