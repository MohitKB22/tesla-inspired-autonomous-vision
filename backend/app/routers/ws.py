"""WebSocket endpoint for live inference events.

Protocol
--------
On connect the server sends one ``{"type": "connected", ...}`` frame with the
job's metadata, then a stream of ``{"type": "frame", "data": <FrameEvent>}``
messages, and finally ``{"type": "complete", ...}`` before closing.

The client may send ``{"action": "ping"}`` at any time and will receive
``{"type": "pong"}``; anything else is answered with a structured error rather
than closing the socket, so a buggy client cannot take down its own stream.

Disconnects are expected and handled quietly - a user closing the tab is normal,
not an error worth logging at warning level.
"""

from __future__ import annotations

import asyncio
import contextlib
import json

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from app.logging_config import get_logger, job_id_var
from app.metrics import metrics
from app.state import AppState, get_state
from inference.jobs import JobStatus

logger = get_logger(__name__)
router = APIRouter(tags=["websocket"])

#: Seconds of client silence before the server sends a keepalive ping.
KEEPALIVE_INTERVAL = 20.0


@router.websocket("/ws/inference/{job_id}")
async def inference_stream(
    websocket: WebSocket, job_id: str, state: AppState = Depends(get_state)
) -> None:
    """Stream frame events for a job."""
    await websocket.accept()
    token = job_id_var.set(job_id)
    metrics.increment("avp_websocket_connections_total")

    job = state.job_manager.get(job_id)
    if job is None:
        await _send(websocket, {
            "type": "error",
            "error": "job_not_found",
            "message": f"No job with id '{job_id}'.",
        })
        await websocket.close(code=4404)
        job_id_var.reset(token)
        return

    await _send(websocket, {
        "type": "connected",
        "job_id": job_id,
        "status": job.status.value,
        "mode": job.mode,
        "demo": job.demo,
        "source": job.source_info.to_dict() if job.source_info else None,
        "disclaimer": "Research / Simulation Only - Not for Real-World Driving",
    })

    reader = asyncio.create_task(_read_control_messages(websocket, state, job_id))
    frames_sent = 0

    try:
        async for event in state.job_manager.subscribe(job_id):
            await _send(websocket, {"type": "frame", "data": event})
            frames_sent += 1

        final = state.job_manager.get(job_id)
        await _send(websocket, {
            "type": "complete",
            "job_id": job_id,
            "status": final.status.value if final else JobStatus.COMPLETED.value,
            "error": final.error if final else None,
            "frames_sent": frames_sent,
            "summary": final.summary.to_dict() if final else {},
        })

    except WebSocketDisconnect:
        logger.info("client disconnected from job %s after %d frames", job_id, frames_sent)
    except KeyError:
        await _send(websocket, {
            "type": "error",
            "error": "job_not_found",
            "message": f"Job '{job_id}' is no longer available.",
        })
    except Exception as exc:
        logger.exception("websocket stream failed for job %s", job_id)
        await _send(websocket, {
            "type": "error",
            "error": "stream_failed",
            "message": f"{type(exc).__name__}: {exc}",
        })
    finally:
        reader.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reader
        if websocket.client_state is WebSocketState.CONNECTED:
            with contextlib.suppress(RuntimeError):
                await websocket.close()
        metrics.increment("avp_websocket_frames_sent_total", frames_sent)
        job_id_var.reset(token)


async def _read_control_messages(
    websocket: WebSocket, state: AppState, job_id: str
) -> None:
    """Handle inbound control messages for the lifetime of the connection."""
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                await _send(websocket, {
                    "type": "error",
                    "error": "invalid_json",
                    "message": "Control messages must be JSON objects.",
                })
                continue

            action = str(message.get("action", "")).lower()
            if action == "ping":
                await _send(websocket, {"type": "pong"})
            elif action == "stop":
                await state.job_manager.stop(job_id)
                await _send(websocket, {"type": "stopping", "job_id": job_id})
            elif action == "status":
                job = state.job_manager.get(job_id)
                await _send(websocket, {
                    "type": "status",
                    "data": job.to_dict() if job else None,
                })
            else:
                await _send(websocket, {
                    "type": "error",
                    "error": "unknown_action",
                    "message": (
                        f"Unknown action '{action}'. Supported: ping, stop, status."
                    ),
                })
    except (WebSocketDisconnect, RuntimeError):
        return
    except asyncio.CancelledError:
        raise


async def _send(websocket: WebSocket, payload: dict) -> None:
    """Send JSON, tolerating a socket the client has already closed."""
    if websocket.client_state is not WebSocketState.CONNECTED:
        return
    with contextlib.suppress(WebSocketDisconnect, RuntimeError):
        await websocket.send_json(payload)
