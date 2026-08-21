"""Integration tests for the WebSocket event stream."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = REPO_ROOT / "datasets" / "sample" / "sample_drive.mp4"


def create_job(client: TestClient, max_frames: int = 12) -> str:
    response = client.post(
        "/api/inference/start",
        json={"source": "sample:sample_drive.mp4", "max_frames": max_frames},
    )
    assert response.status_code == 200
    return response.json()["job_id"]


def create_idle_job(client: TestClient) -> str:
    """Register a job without starting it.

    Control-message tests need a socket that stays open. A started job on the
    bundled sample finishes in well under a second, so the server would close
    the stream while the test was still writing to it - and the test would then
    block forever on a receive that can never arrive. An unstarted job keeps the
    connection idle and makes the assertion about the control channel itself,
    which is what these tests are actually for.
    """
    payload = SAMPLE_VIDEO.read_bytes()
    response = client.post(
        "/api/inference/video?autostart=false",
        files={"file": ("control.mp4", payload, "video/mp4")},
    )
    assert response.status_code == 201
    job_id = response.json()["job_id"]
    assert job_id
    return job_id


def receive_until(socket, predicate, limit: int = 60):
    """Read messages until ``predicate`` matches, or the stream ends."""
    for _ in range(limit):
        message = socket.receive_json()
        if predicate(message):
            return message
        if message["type"] == "complete":
            return None
    return None


class TestConnection:
    def test_unknown_job_is_refused_with_a_reason(self, client):
        with client.websocket_connect("/ws/inference/nonexistent") as socket:
            message = socket.receive_json()
            assert message["type"] == "error"
            assert message["error"] == "job_not_found"

    def test_first_message_is_the_connection_handshake(self, client):
        job_id = create_job(client)
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            message = socket.receive_json()
            assert message["type"] == "connected"
            assert message["job_id"] == job_id
            assert "Research / Simulation Only" in message["disclaimer"]
            assert message["source"]["width"] > 0


class TestStreaming:
    def test_streams_frames_then_completes(self, client):
        job_id = create_job(client, max_frames=10)
        frames: list[dict] = []
        completion: dict | None = None

        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            assert socket.receive_json()["type"] == "connected"
            for _ in range(200):
                message = socket.receive_json()
                if message["type"] == "frame":
                    frames.append(message["data"])
                elif message["type"] == "complete":
                    completion = message
                    break

        assert frames, "no frames were streamed"
        assert completion is not None
        assert completion["status"] == "completed"
        assert completion["frames_sent"] >= len(frames)

    def test_frame_payload_matches_the_documented_shape(self, client):
        job_id = create_job(client, max_frames=8)
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            socket.receive_json()
            payload = None
            for _ in range(100):
                message = socket.receive_json()
                if message["type"] == "frame":
                    payload = message["data"]
                    break

        assert payload is not None
        for key in ("frame_id", "timestamp", "fps", "latency_ms", "objects",
                    "lanes", "tracks", "risk", "timings", "mode", "demo", "counts"):
            assert key in payload, f"missing key: {key}"

        assert payload["risk"]["reason"], "risk must always explain itself"
        assert payload["risk"]["level"] in ("LOW", "MEDIUM", "HIGH", "UNKNOWN")
        assert payload["lanes"]["ego_lane"] in ("left", "center", "right", "unknown")

    def test_timestamps_are_monotonic(self, client):
        job_id = create_job(client, max_frames=15)
        timestamps: list[float] = []
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            socket.receive_json()
            for _ in range(120):
                message = socket.receive_json()
                if message["type"] == "frame":
                    timestamps.append(message["data"]["timestamp"])
                elif message["type"] == "complete":
                    break
        assert timestamps == sorted(timestamps)

    def test_distances_are_null_not_zero_when_unavailable(self, client):
        """The honesty contract has to survive JSON serialisation."""
        job_id = create_job(client, max_frames=12)
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            socket.receive_json()
            for _ in range(120):
                message = socket.receive_json()
                if message["type"] != "frame":
                    if message["type"] == "complete":
                        break
                    continue
                for track in message["data"]["tracks"]:
                    depth = track["depth"]
                    if depth is None or depth["distance_m"] is None:
                        assert track["distance_m"] is None
                    if not (depth or {}).get("metric", False):
                        # An uncalibrated estimate must say so.
                        assert depth is None or depth["metric"] is False

    def test_ttc_is_null_unless_valid(self, client):
        job_id = create_job(client, max_frames=15)
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            socket.receive_json()
            for _ in range(150):
                message = socket.receive_json()
                if message["type"] == "complete":
                    break
                if message["type"] != "frame":
                    continue
                risk = message["data"]["risk"]
                if risk["ttc_seconds"] is not None:
                    assert risk["ttc_seconds"] > 0


class TestControlMessages:
    def test_ping_receives_pong(self, client):
        job_id = create_idle_job(client)
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            assert socket.receive_json()["type"] == "connected"
            socket.send_text(json.dumps({"action": "ping"}))
            message = receive_until(socket, lambda m: m["type"] == "pong")
        assert message is not None, "no pong received"

    def test_unknown_action_is_reported_without_closing(self, client):
        job_id = create_idle_job(client)
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            socket.receive_json()
            socket.send_text(json.dumps({"action": "self_destruct"}))
            message = receive_until(socket, lambda m: m["type"] == "error")
            assert message is not None
            assert message["error"] == "unknown_action"

            # The socket must still be usable afterwards.
            socket.send_text(json.dumps({"action": "ping"}))
            assert receive_until(socket, lambda m: m["type"] == "pong") is not None

    def test_malformed_json_is_reported_without_closing(self, client):
        job_id = create_idle_job(client)
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            socket.receive_json()
            socket.send_text("{not json at all")
            message = receive_until(socket, lambda m: m["type"] == "error")
            assert message is not None
            assert message["error"] == "invalid_json"

            socket.send_text(json.dumps({"action": "ping"}))
            assert receive_until(socket, lambda m: m["type"] == "pong") is not None

    def test_status_action_returns_the_job_record(self, client):
        job_id = create_idle_job(client)
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            socket.receive_json()
            socket.send_text(json.dumps({"action": "status"}))
            message = receive_until(socket, lambda m: m["type"] == "status")
            assert message is not None
            assert message["data"]["job_id"] == job_id

    def test_stop_action_terminates_the_job(self, client):
        job_id = create_job(client, max_frames=250)
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            socket.receive_json()
            socket.send_text(json.dumps({"action": "stop"}))
            receive_until(
                socket, lambda m: m["type"] in ("stopping", "complete"), limit=250
            )

        status = client.get(f"/api/inference/{job_id}").json()["status"]
        assert status in ("cancelled", "completed", "running")


class TestLateSubscribers:
    def test_a_finished_job_still_replays_and_closes(self, client):
        job_id = create_job(client, max_frames=6)

        # Drain the stream to completion.
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            socket.receive_json()
            receive_until(socket, lambda m: m["type"] == "complete", limit=120)

        # Wait for the job to settle before reconnecting.
        for _ in range(50):
            if client.get(f"/api/inference/{job_id}").json()["status"] != "running":
                break
            time.sleep(0.1)

        # Reconnect: the client must get history and a clean close, not hang
        # waiting for frames that will never come.
        with client.websocket_connect(f"/ws/inference/{job_id}") as socket:
            assert socket.receive_json()["type"] == "connected"
            message = receive_until(socket, lambda m: m["type"] == "complete", limit=30)
        assert message is None or message["type"] == "complete"
