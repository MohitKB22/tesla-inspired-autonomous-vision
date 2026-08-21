"""Liveness, readiness, metrics and effective-configuration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from app.metrics import metrics
from app.schemas import ConfigResponse, HealthResponse, ReadinessResponse
from app.state import AppState, get_state

router = APIRouter(tags=["system"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    description="Always 200 while the process is running. Does not touch models.",
)
async def health(state: AppState = Depends(get_state)) -> HealthResponse:
    return HealthResponse(
        app=state.settings.app_name,
        version=state.version,
        env=state.settings.env,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe",
    description=(
        "Reports whether every pipeline stage resolved successfully. Returns 503 "
        "when a stage is unavailable, so an orchestrator will not route traffic "
        "to an instance that cannot actually run inference. A `degraded` status "
        "still returns 200: the service works, but a backend was substituted."
    ),
    responses={503: {"description": "One or more stages are unavailable"}},
)
async def ready(response: Response, state: AppState = Depends(get_state)) -> ReadinessResponse:
    result = state.readiness()
    if result["status"] == "not_ready":
        response.status_code = 503
    metrics.set_gauge("avp_stages_ready", float(result["stages_ready"]))
    metrics.set_gauge("avp_active_jobs", float(result["active_jobs"]))
    return ReadinessResponse(**result)


@router.get(
    "/metrics",
    summary="Prometheus metrics",
    response_class=Response,
    description="Text exposition format. Scrape per worker process.",
)
async def prometheus_metrics(state: AppState = Depends(get_state)) -> Response:
    stats = state.job_manager.shared_pipeline.stats()
    metrics.set_gauge("avp_pipeline_frames_processed", float(stats["frames_processed"]))
    metrics.set_gauge("avp_pipeline_stage_errors", float(stats["stage_errors"]))
    metrics.set_gauge("avp_active_jobs", float(state.job_manager.active_job_count))
    return Response(
        content=metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get(
    "/api/config",
    response_model=ConfigResponse,
    tags=["config"],
    summary="Effective runtime configuration",
    description="Secrets are redacted. Useful for confirming which profile is live.",
)
async def get_config(state: AppState = Depends(get_state)) -> ConfigResponse:
    settings = state.settings
    return ConfigResponse(
        app={
            "name": settings.app_name,
            "version": state.version,
            "env": settings.env,
        },
        pipeline=state.pipeline_config.summary(),
        limits={
            "max_upload_mb": settings.max_upload_mb,
            "max_concurrent_jobs": settings.max_concurrent_jobs,
            "max_queue_size": settings.max_queue_size,
            "job_timeout_seconds": settings.job_timeout_seconds,
            "allowed_video_extensions": sorted(settings.video_extensions),
            "allowed_image_extensions": sorted(settings.image_extensions),
        },
        settings=settings.redacted_dict(),
    )
