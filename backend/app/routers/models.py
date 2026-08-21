"""Model registry endpoint.

Surfaces exactly which backend is running for every stage, whether it is the one
that was requested, and what its documented limitations are. This is how a
degraded run stays visible rather than silent.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.schemas import ModelInfoResponse, ModelsResponse
from app.state import AppState, get_state

router = APIRouter(prefix="/api", tags=["models"])


@router.get(
    "/models",
    response_model=ModelsResponse,
    summary="Active model backends and their status",
    description=(
        "Reports one entry per pipeline stage. `degraded_from` is set when a "
        "requested backend was unavailable and a fallback is in use; "
        "`device_resolved` shows the device actually in use, which can differ "
        "from the request when CUDA is unavailable."
    ),
)
async def list_models(state: AppState = Depends(get_state)) -> ModelsResponse:
    infos = state.job_manager.shared_pipeline.model_info()

    # The resolved device is whatever the detector actually landed on - it is
    # the stage that would fail first if CUDA were missing.
    detector = next((i for i in infos if i.stage == "detection"), None)
    device_resolved = detector.device if detector else state.pipeline_config.device

    return ModelsResponse(
        mode=state.pipeline_config.mode.value,
        device_requested=state.pipeline_config.device,
        device_resolved=device_resolved,
        strict_models=state.pipeline_config.strict_models,
        all_available=all(info.available for info in infos),
        models=[ModelInfoResponse(**info.to_dict()) for info in infos],
    )
