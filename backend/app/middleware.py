"""Request middleware: correlation IDs, timing, metrics and error shaping."""

from __future__ import annotations

import time
import uuid

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.logging_config import get_logger, request_id_var
from app.metrics import metrics

logger = get_logger(__name__)

#: Header clients can set to propagate their own correlation id.
REQUEST_ID_HEADER = "X-Request-ID"


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assign a request ID, time the request, and record metrics.

    The ID is attached to the ``ContextVar`` the log formatter reads, echoed in
    the response header, and included in error bodies - so a user can quote it
    and an operator can find every line for that request.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        incoming = request.headers.get(REQUEST_ID_HEADER, "").strip()
        request_id = incoming[:64] if incoming else uuid.uuid4().hex[:16]
        token = request_id_var.set(request_id)
        request.state.request_id = request_id

        started = time.perf_counter()
        route = _route_label(request)

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - started) * 1000
            metrics.increment("avp_requests_total", route=route, method=request.method, status="500")
            metrics.increment("avp_request_errors_total", route=route)
            logger.exception(
                "unhandled error in %s %s", request.method, request.url.path,
                extra={"route": route, "duration_ms": round(duration_ms, 2)},
            )
            request_id_var.reset(token)
            # Deliberately generic: internal details go to the log, not the wire.
            return JSONResponse(
                status_code=500,
                content={
                    "error": "internal_error",
                    "message": "An internal error occurred. Quote the request_id when reporting it.",
                    "request_id": request_id,
                    "status_code": 500,
                },
                headers={REQUEST_ID_HEADER: request_id},
            )

        duration_ms = (time.perf_counter() - started) * 1000
        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers["X-Response-Time-ms"] = f"{duration_ms:.2f}"

        metrics.increment(
            "avp_requests_total",
            route=route,
            method=request.method,
            status=str(response.status_code),
        )
        metrics.observe("avp_request_duration_ms", duration_ms)
        if response.status_code >= 500:
            metrics.increment("avp_request_errors_total", route=route)

        if request.url.path not in ("/health", "/metrics", "/ready"):
            logger.info(
                "%s %s -> %d",
                request.method, request.url.path, response.status_code,
                extra={
                    "route": route,
                    "status_code": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                },
            )

        request_id_var.reset(token)
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach conservative security headers to every response."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        return response


def _route_label(request: Request) -> str:
    """Low-cardinality route label.

    Uses the matched route template where available so ``/api/results/abc123``
    and ``/api/results/def456`` share one metric series instead of creating one
    per job id.
    """
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return str(path or request.url.path)
