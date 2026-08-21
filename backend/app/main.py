"""FastAPI application entrypoint.

Run with::

    cd apps/backend && uvicorn app.main:app --reload

Interactive API docs: http://localhost:8000/docs
"""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

# The repository root must be importable so `ml`, `inference` and `datasets`
# resolve when uvicorn is started from apps/backend. Doing it here (rather than
# relying on PYTHONPATH) means `uvicorn app.main:app` works from a fresh shell.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from app import __version__  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.logging_config import configure_logging, get_logger  # noqa: E402
from app.metrics import metrics  # noqa: E402
from app.middleware import (  # noqa: E402
    REQUEST_ID_HEADER,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from app.routers import datasets, health, inference, models, ws  # noqa: E402
from app.state import AppState  # noqa: E402

logger = get_logger(__name__)

DISCLAIMER = "Research / Simulation Only - Not for Real-World Driving"

DESCRIPTION = f"""
**{DISCLAIMER}**

A perception research and simulation platform for prerecorded driving video.
It performs object detection, lane detection, traffic sign/light recognition,
monocular depth estimation, multi-object tracking and collision-risk estimation,
and streams the results to a dashboard over WebSocket.

### What this is not

This system does **not** control a vehicle and contains no vehicle-control code.
It is not an ADAS product and has not been validated against any automotive
safety standard (ISO 26262, ISO 21448/SOTIF, UNECE). Its outputs must never be
used for a safety-critical decision.

### Reading the output honestly

* `depth.metric` is `false` whenever the camera is uncalibrated - distances are
  then *estimates*, not measurements.
* `ttc_seconds` is `null` unless a time-to-collision is mathematically valid
  (the object is closing, with usable depth quality).
* `risk.reason` always explains why a level was produced. `HIGH` requires the
  object to be inside the predicted ego path, closing, and confirmed over
  several frames - proximity alone never produces it.
* `demo: true` marks synthetic results from demo mode. Real and demo results are
  never mixed.

### Getting started

1. `GET /api/datasets` - see what media is available
2. `POST /api/inference/start` with `{{"source": "sample:sample_drive.mp4"}}`
3. Connect to `ws://.../ws/inference/{{job_id}}` for the live event stream
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build shared state on startup, release it on shutdown."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)

    logger.info(
        "starting %s v%s", settings.app_name, __version__,
        extra={
            "env": settings.env,
            "mode": settings.inference_mode,
            "device": settings.device,
            "profile": settings.config_profile or "default",
        },
    )
    logger.warning("SAFETY NOTICE: %s", DISCLAIMER)

    state = AppState(settings)
    app.state.app_state = state

    readiness = state.readiness()
    if readiness["status"] != "ready":
        for issue in readiness["issues"]:
            logger.warning("startup issue: %s", issue)
    logger.info(
        "pipeline ready: %d/%d stages",
        readiness["stages_ready"], readiness["stages_total"],
    )

    try:
        yield
    finally:
        logger.info("shutting down")
        await state.shutdown()


app = FastAPI(
    title="Autonomous Vision Platform",
    description=DESCRIPTION,
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    contact={"name": "Autonomous Vision Platform", "url": "https://github.com/"},
    license_info={"name": "MIT", "url": "https://opensource.org/licenses/MIT"},
    openapi_tags=[
        {"name": "system", "description": "Health, readiness and metrics probes."},
        {"name": "config", "description": "Effective runtime configuration."},
        {"name": "models", "description": "Active backends, versions and limitations."},
        {"name": "datasets", "description": "Configured datasets and their availability."},
        {"name": "inference", "description": "Image and video inference, job control."},
        {"name": "media", "description": "Playback of sample and uploaded media."},
        {"name": "websocket", "description": "Live frame event streaming."},
    ],
)

_settings = get_settings()

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", REQUEST_ID_HEADER],
    expose_headers=[REQUEST_ID_HEADER, "X-Response-Time-ms"],
    max_age=3600,
)

app.include_router(health.router)
app.include_router(models.router)
app.include_router(datasets.router)
app.include_router(inference.router)
app.include_router(inference.results_router)
app.include_router(inference.media_router)
app.include_router(ws.router)


# ------------------------------------------------------------ error shaping


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return a consistent error body whether the detail is a string or a dict."""
    request_id = getattr(request.state, "request_id", None)

    if isinstance(exc.detail, dict):
        body = {**exc.detail}
        body.setdefault("status_code", exc.status_code)
        body.setdefault("error", "http_error")
        body["request_id"] = request_id
    else:
        body = {
            "error": "http_error",
            "message": str(exc.detail),
            "status_code": exc.status_code,
            "request_id": request_id,
        }

    return JSONResponse(status_code=exc.status_code, content=body, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Report validation failures with the offending field paths."""
    metrics.increment("avp_validation_errors_total")
    errors = [
        {
            "field": ".".join(str(part) for part in error.get("loc", [])[1:]) or "body",
            "message": error.get("msg", "invalid value"),
            "type": error.get("type", "value_error"),
        }
        for error in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": "Request validation failed. See `details` for the offending fields.",
            "status_code": 422,
            "request_id": getattr(request.state, "request_id", None),
            "details": {"errors": errors},
        },
    )


@app.get("/", tags=["system"], summary="Service banner")
async def root() -> dict[str, object]:
    """Human-friendly entrypoint pointing at the docs."""
    return {
        "name": "Autonomous Vision Platform",
        "version": __version__,
        "disclaimer": DISCLAIMER,
        "docs": "/docs",
        "health": "/health",
        "ready": "/ready",
        "metrics": "/metrics",
        "websocket": "/ws/inference/{job_id}",
    }
