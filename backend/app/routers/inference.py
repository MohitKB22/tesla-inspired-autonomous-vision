"""Inference endpoints: single image, video upload, and job control."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from app.logging_config import get_logger
from app.metrics import metrics
from app.schemas import (
    FrameEventSchema,
    JobResponse,
    JobResultsResponse,
    StartJobRequest,
    StopJobRequest,
    UploadResponse,
)
from app.security import (
    UnsafeUploadError,
    enforce_size,
    parse_source_identifier,
    resolve_within,
    sniff_content_kind,
    unique_filename,
    validate_extension,
)
from app.state import AppState, get_state
from inference.video import VideoSourceError, decode_image_bytes

logger = get_logger(__name__)
router = APIRouter(prefix="/api/inference", tags=["inference"])

#: Bytes read per chunk when streaming an upload to disk.
CHUNK_SIZE = 1024 * 1024


def _discard(path: Path) -> None:
    """Delete a partial upload, never raising.

    Cleanup runs on the error path. If the delete itself fails - a read-only
    volume, a permissions problem, a file already gone - that failure must not
    replace the real, actionable error with an opaque 500.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("could not remove partial upload %s: %s", path, exc)


def _websocket_url(request: Request, job_id: str) -> str:
    scheme = "wss" if request.url.scheme == "https" else "ws"
    return f"{scheme}://{request.url.netloc}/ws/inference/{job_id}"


def _resolve_source(state: AppState, source: str) -> Path:
    """Turn a ``scheme:path`` identifier into a validated absolute path.

    Every branch runs through :func:`resolve_within`, so a crafted identifier
    cannot escape its allowed root even via symlinks.
    """
    scheme, relative = parse_source_identifier(source)

    roots = {
        "sample": state.settings.sample_path,
        "upload": state.settings.upload_path,
        "dataset": state.settings.dataset_path,
    }
    path = resolve_within(roots[scheme], *Path(relative).parts)

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail={
                "error": "source_not_found",
                "message": (
                    f"No {scheme} source at '{relative}'. "
                    + (
                        f"Available samples: {state.sample_files()}"
                        if scheme == "sample"
                        else "Check the identifier and try again."
                    )
                ),
                "status_code": 404,
            },
        )
    return path


# ------------------------------------------------------------------- image


@router.post(
    "/image",
    response_model=FrameEventSchema,
    summary="Run inference on a single image",
    description=(
        "Synchronous, stateless single-frame inference. Tracking and risk are "
        "computed but a single frame provides no temporal evidence, so risk will "
        "typically be LOW or UNKNOWN with a reason saying exactly that."
    ),
    responses={
        400: {"description": "Undecodable image"},
        413: {"description": "Payload exceeds the configured limit"},
        415: {"description": "Unsupported file type"},
    },
)
async def infer_image(
    file: UploadFile = File(..., description="Image file"),
    state: AppState = Depends(get_state),
) -> FrameEventSchema:
    settings = state.settings

    try:
        validate_extension(file.filename or "", settings.image_extensions, kind="image")
    except UnsafeUploadError as exc:
        raise HTTPException(
            status_code=415,
            detail={"error": exc.code, "message": str(exc), "status_code": 415},
        ) from exc

    payload = await file.read()
    try:
        enforce_size(len(payload), settings.max_upload_bytes)
    except UnsafeUploadError as exc:
        raise HTTPException(
            status_code=413,
            detail={"error": exc.code, "message": str(exc), "status_code": 413},
        ) from exc

    # Confirm the bytes match the claimed type rather than trusting the suffix.
    sniffed = sniff_content_kind(payload[:32])
    if sniffed == "video":
        raise HTTPException(
            status_code=415,
            detail={
                "error": "unsupported_media_type",
                "message": "This looks like a video. Use POST /api/inference/video.",
                "status_code": 415,
            },
        )

    try:
        image = decode_image_bytes(payload)
    except VideoSourceError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "decode_failed", "message": str(exc), "status_code": 400},
        ) from exc

    pipeline = state.job_manager.shared_pipeline
    # A one-shot request must not inherit track state from a previous request.
    pipeline.reset()
    event = pipeline.process_frame(image, frame_id=0, timestamp=0.0)

    metrics.increment("avp_image_inferences_total")
    metrics.observe("avp_inference_latency_ms", event.latency_ms)
    return FrameEventSchema(**event.to_dict())


# ------------------------------------------------------------------- video


@router.post(
    "/video",
    response_model=UploadResponse,
    status_code=201,
    summary="Upload a video and create an inference job",
    description=(
        "Streams the upload to disk with size enforced mid-stream, then registers "
        "a job. Pass `autostart=true` to begin processing immediately; otherwise "
        "call POST /api/inference/start."
    ),
    responses={
        413: {"description": "Payload exceeds the configured limit"},
        415: {"description": "Unsupported file type"},
        429: {"description": "Too many concurrent jobs"},
    },
)
async def upload_video(
    request: Request,
    file: UploadFile = File(..., description="Video file"),
    autostart: bool = Query(default=True, description="Start processing immediately"),
    max_frames: int | None = Query(default=None, ge=1, le=100_000),
    state: AppState = Depends(get_state),
) -> UploadResponse:
    settings = state.settings

    try:
        validate_extension(file.filename or "", settings.video_extensions, kind="video")
        upload_id, stored_name = unique_filename(file.filename or "upload.mp4")
    except UnsafeUploadError as exc:
        raise HTTPException(
            status_code=415,
            detail={"error": exc.code, "message": str(exc), "status_code": 415},
        ) from exc

    destination = resolve_within(settings.upload_path, stored_name)
    destination.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    header = b""
    try:
        with destination.open("wb") as handle:
            while chunk := await file.read(CHUNK_SIZE):
                total += len(chunk)
                if not header:
                    header = chunk[:32]
                # Enforce mid-stream so a huge upload is cut off early rather
                # than after it has already consumed the disk.
                enforce_size(total, settings.max_upload_bytes)
                handle.write(chunk)
    except UnsafeUploadError as exc:
        _discard(destination)
        raise HTTPException(
            status_code=413,
            detail={"error": exc.code, "message": str(exc), "status_code": 413},
        ) from exc
    except OSError as exc:
        _discard(destination)
        logger.exception("failed to write upload")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "storage_error",
                "message": "Could not store the upload. Check server disk space and permissions.",
                "status_code": 500,
            },
        ) from exc

    if total == 0:
        _discard(destination)
        raise HTTPException(
            status_code=400,
            detail={
                "error": "empty_upload",
                "message": "The uploaded file is empty.",
                "status_code": 400,
            },
        )

    if sniff_content_kind(header) == "image":
        _discard(destination)
        raise HTTPException(
            status_code=415,
            detail={
                "error": "unsupported_media_type",
                "message": "This looks like an image. Use POST /api/inference/image.",
                "status_code": 415,
            },
        )

    try:
        job = await state.job_manager.create(destination, max_frames=max_frames)
    except VideoSourceError as exc:
        _discard(destination)
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_video", "message": str(exc), "status_code": 400},
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=429,
            detail={"error": "too_many_jobs", "message": str(exc), "status_code": 429},
        ) from exc

    if autostart:
        await state.job_manager.start(job.job_id, max_frames=max_frames)

    metrics.increment("avp_uploads_total")
    return UploadResponse(
        upload_id=upload_id,
        filename=stored_name,
        size_bytes=total,
        kind="video",
        job_id=job.job_id,
        websocket_url=_websocket_url(request, job.job_id),
    )


# ----------------------------------------------------------- job lifecycle


@router.post(
    "/start",
    response_model=JobResponse,
    summary="Start inference on a sample, upload or dataset file",
    responses={
        404: {"description": "Source not found"},
        429: {"description": "Too many concurrent jobs"},
    },
)
async def start_job(
    request: Request,
    payload: StartJobRequest,
    state: AppState = Depends(get_state),
) -> JobResponse:
    try:
        source_path = _resolve_source(state, payload.source)
    except UnsafeUploadError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": exc.code, "message": str(exc), "status_code": 400},
        ) from exc

    try:
        job = await state.job_manager.create(
            source_path, max_frames=payload.max_frames, fps=payload.fps
        )
    except VideoSourceError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_source", "message": str(exc), "status_code": 400},
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=429,
            detail={"error": "too_many_jobs", "message": str(exc), "status_code": 429},
        ) from exc

    await state.job_manager.start(job.job_id, max_frames=payload.max_frames, fps=payload.fps)
    metrics.increment("avp_jobs_started_total")

    return JobResponse(
        **job.to_dict(), websocket_url=_websocket_url(request, job.job_id)
    )


@router.post(
    "/stop",
    response_model=JobResponse,
    summary="Stop a running job",
    responses={404: {"description": "Unknown job"}},
)
async def stop_job(
    payload: StopJobRequest, state: AppState = Depends(get_state)
) -> JobResponse:
    try:
        job = await state.job_manager.stop(payload.job_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "job_not_found",
                "message": f"No job with id '{payload.job_id}'.",
                "status_code": 404,
            },
        ) from exc
    metrics.increment("avp_jobs_stopped_total")
    return JobResponse(**job.to_dict())


@router.get(
    "/jobs",
    response_model=list[JobResponse],
    summary="List known jobs, newest first",
)
async def list_jobs(state: AppState = Depends(get_state)) -> list[JobResponse]:
    return [JobResponse(**job) for job in state.job_manager.list_jobs()]


@router.get(
    "/{job_id}",
    response_model=JobResponse,
    summary="Job status",
    responses={404: {"description": "Unknown job"}},
)
async def get_job(
    job_id: str, request: Request, state: AppState = Depends(get_state)
) -> JobResponse:
    job = state.job_manager.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "job_not_found",
                "message": f"No job with id '{job_id}'.",
                "status_code": 404,
            },
        )
    return JobResponse(**job.to_dict(), websocket_url=_websocket_url(request, job_id))


# ----------------------------------------------------------------- results

results_router = APIRouter(prefix="/api/results", tags=["inference"])


@results_router.get(
    "/{job_id}",
    response_model=JobResultsResponse,
    summary="Exportable results for a job",
    description=(
        "Returns the job summary plus a bounded window of recent frame events "
        "and the full MEDIUM/HIGH risk timeline. Event history is capped in "
        "memory, so `events_available` may be lower than `frames_processed` for "
        "a long run."
    ),
    responses={404: {"description": "Unknown job"}},
)
async def get_results(
    job_id: str,
    limit: int = Query(default=200, ge=1, le=2000),
    state: AppState = Depends(get_state),
) -> JobResultsResponse:
    try:
        return JobResultsResponse(**state.job_manager.results(job_id, limit=limit))
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "job_not_found",
                "message": f"No job with id '{job_id}'.",
                "status_code": 404,
            },
        ) from exc


# ------------------------------------------------------------------- media

media_router = APIRouter(prefix="/api/media", tags=["media"])


@media_router.get(
    "/{scheme}/{filename:path}",
    summary="Serve sample or uploaded media for playback",
    description=(
        "The dashboard renders the source video in a <video> element and draws "
        "overlays on a canvas above it. Only the sample and upload directories "
        "are reachable, and every path is verified to stay inside its root."
    ),
    responses={404: {"description": "File not found"}},
)
async def get_media(
    scheme: str, filename: str, state: AppState = Depends(get_state)
) -> FileResponse:
    roots = {
        "sample": state.settings.sample_path,
        "upload": state.settings.upload_path,
    }
    if scheme not in roots:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "not_found",
                "message": f"Unknown media scheme '{scheme}'. Use 'sample' or 'upload'.",
                "status_code": 404,
            },
        )

    try:
        path = resolve_within(roots[scheme], *Path(filename).parts)
    except UnsafeUploadError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": exc.code, "message": str(exc), "status_code": 400},
        ) from exc

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail={
                "error": "not_found",
                "message": f"No media file '{filename}'.",
                "status_code": 404,
            },
        )

    media_types = {
        ".mp4": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo", ".mov": "video/quicktime",
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".bmp": "image/bmp",
    }
    return FileResponse(
        path,
        media_type=media_types.get(path.suffix.lower(), "application/octet-stream"),
        filename=path.name,
    )


__all__ = ["media_router", "results_router", "router"]
