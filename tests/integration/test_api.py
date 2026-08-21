"""Integration tests for the FastAPI application.

These run the real app with the real pipeline against the bundled sample media -
no mocking of the perception stack, because the thing most worth testing is that
the wiring between HTTP, the job manager and the pipeline actually holds.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = REPO_ROOT / "datasets" / "sample" / "sample_drive.mp4"


def png_bytes(width: int = 320, height: int = 192) -> bytes:
    image = np.full((height, width, 3), 80, dtype=np.uint8)
    cv2.rectangle(image, (100, 90), (180, 150), (30, 30, 35), -1)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


def wait_for_terminal_state(client: TestClient, job_id: str, timeout: float = 60.0) -> dict:
    """Poll a job until it reaches a terminal state."""
    deadline = time.time() + timeout
    payload: dict = {}
    while time.time() < deadline:
        payload = client.get(f"/api/inference/{job_id}").json()
        if payload["status"] in ("completed", "failed", "cancelled"):
            return payload
        time.sleep(0.2)
    pytest.fail(f"job {job_id} did not finish within {timeout}s (last: {payload.get('status')})")


class TestSystemEndpoints:
    def test_health_is_always_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert "Research / Simulation Only" in body["disclaimer"]

    def test_ready_reports_stage_counts(self, client):
        response = client.get("/ready")
        assert response.status_code in (200, 503)
        body = response.json()
        assert body["stages_total"] == 6
        assert body["status"] in ("ready", "degraded", "not_ready")

    def test_metrics_is_prometheus_text(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        assert "avp_uptime_seconds" in response.text

    def test_root_points_at_the_docs(self, client):
        body = client.get("/").json()
        assert body["docs"] == "/docs"
        assert "Research / Simulation Only" in body["disclaimer"]

    def test_openapi_schema_is_generated(self, client):
        schema = client.get("/openapi.json").json()
        assert schema["info"]["title"] == "Autonomous Vision Platform"
        for path in ("/health", "/api/inference/start", "/api/models"):
            assert path in schema["paths"]

    def test_every_response_carries_a_request_id(self, client):
        response = client.get("/health")
        assert response.headers.get("X-Request-ID")
        assert response.headers.get("X-Response-Time-ms")

    def test_client_request_id_is_echoed(self, client):
        response = client.get("/health", headers={"X-Request-ID": "my-trace-id"})
        assert response.headers["X-Request-ID"] == "my-trace-id"

    def test_security_headers_are_present(self, client):
        headers = client.get("/health").headers
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["X-Frame-Options"] == "DENY"


class TestConfigAndModels:
    def test_config_redacts_and_discloses(self, client):
        body = client.get("/api/config").json()
        assert "Research / Simulation Only" in body["disclaimer"]
        assert "pipeline" in body and "limits" in body
        assert body["settings"]["calibrated"] in (True, False)

    def test_models_lists_every_stage(self, client):
        body = client.get("/api/models").json()
        stages = {m["stage"] for m in body["models"]}
        assert stages == {"detection", "lanes", "traffic_signs", "depth", "tracking", "risk"}

    def test_models_report_limitations(self, client):
        body = client.get("/api/models").json()
        for model in body["models"]:
            assert isinstance(model["limitations"], list)
            assert model["status"] in ("ready", "unavailable")

    def test_datasets_lists_availability_and_licenses(self, client):
        body = client.get("/api/datasets").json()
        assert isinstance(body["datasets"], list)
        for entry in body["datasets"]:
            assert entry["license"]
            assert isinstance(entry["available"], bool)
            if not entry["available"]:
                assert entry["setup_hint"]

    def test_sample_media_is_advertised(self, client):
        assert "sample_drive.mp4" in client.get("/api/datasets").json()["samples"]


class TestImageInference:
    def test_returns_a_complete_frame_event(self, client):
        files = {"file": ("frame.png", io.BytesIO(png_bytes()), "image/png")}
        response = client.post("/api/inference/image", files=files)
        assert response.status_code == 200

        body = response.json()
        for key in ("objects", "lanes", "tracks", "risk", "timings", "counts"):
            assert key in body
        assert body["risk"]["reason"]
        assert body["width"] == 320 and body["height"] == 192

    def test_rejects_a_video_extension(self, client):
        files = {"file": ("clip.mp4", io.BytesIO(b"\x00" * 128), "video/mp4")}
        assert client.post("/api/inference/image", files=files).status_code == 415

    def test_rejects_undecodable_bytes(self, client):
        files = {"file": ("broken.png", io.BytesIO(b"definitely not a png"), "image/png")}
        response = client.post("/api/inference/image", files=files)
        assert response.status_code == 400
        assert response.json()["error"] == "decode_failed"

    def test_rejects_video_content_disguised_as_an_image(self, client):
        payload = b"\x00\x00\x00\x20ftypisom" + b"\x00" * 64
        files = {"file": ("fake.png", io.BytesIO(payload), "image/png")}
        response = client.post("/api/inference/image", files=files)
        assert response.status_code == 415
        assert "video" in response.json()["message"].lower()

    def test_single_frame_produces_no_fabricated_risk(self, client):
        """One frame gives no temporal evidence, so HIGH must not appear."""
        files = {"file": ("frame.png", io.BytesIO(png_bytes()), "image/png")}
        body = client.post("/api/inference/image", files=files).json()
        assert body["risk"]["level"] != "HIGH"


class TestJobLifecycle:
    def test_start_run_and_export(self, client):
        start = client.post(
            "/api/inference/start", json={"source": "sample:sample_drive.mp4", "max_frames": 30}
        )
        assert start.status_code == 200
        job = start.json()
        assert job["websocket_url"].endswith(f"/ws/inference/{job['job_id']}")

        final = wait_for_terminal_state(client, job["job_id"])
        assert final["status"] == "completed"
        assert final["summary"]["frames_processed"] > 0
        assert final["summary"]["stage_errors"] == 0
        assert final["progress"] == pytest.approx(1.0, abs=0.2)

        results = client.get(f"/api/results/{job['job_id']}?limit=5").json()
        assert results["events_returned"] > 0
        assert "Research / Simulation Only" in results["disclaimer"]

        event = results["events"][0]
        for key in ("frame_id", "timestamp", "objects", "lanes", "tracks", "risk"):
            assert key in event

    def test_stop_a_running_job(self, client):
        job = client.post(
            "/api/inference/start",
            json={"source": "sample:sample_drive.mp4", "max_frames": 200},
        ).json()
        stopped = client.post("/api/inference/stop", json={"job_id": job["job_id"]})
        assert stopped.status_code == 200
        assert stopped.json()["status"] in ("cancelled", "completed")

    def test_jobs_are_listed_newest_first(self, client):
        client.post("/api/inference/start", json={"source": "sample:sample_drive.mp4",
                                                  "max_frames": 5})
        jobs = client.get("/api/inference/jobs").json()
        assert len(jobs) >= 1
        timestamps = [j["created_at"] for j in jobs]
        assert timestamps == sorted(timestamps, reverse=True)

    def test_unknown_job_returns_404(self, client):
        response = client.get("/api/inference/does-not-exist")
        assert response.status_code == 404
        assert response.json()["error"] == "job_not_found"

    def test_results_for_unknown_job_returns_404(self, client):
        assert client.get("/api/results/nope").status_code == 404


class TestSourceValidation:
    def test_missing_sample_returns_404(self, client):
        response = client.post("/api/inference/start", json={"source": "sample:absent.mp4"})
        assert response.status_code == 404
        assert response.json()["error"] == "source_not_found"

    @pytest.mark.parametrize(
        "source",
        [
            "sample:../../../etc/passwd",
            "sample:/etc/passwd",
            "upload:../../secrets",
            "dataset:../../../root/.ssh/id_rsa",
        ],
    )
    def test_path_traversal_is_blocked(self, client, source):
        response = client.post("/api/inference/start", json={"source": source})
        assert response.status_code == 400
        assert response.json()["error"] in ("path_traversal", "invalid_source")

    def test_unknown_scheme_is_rejected(self, client):
        response = client.post("/api/inference/start", json={"source": "file:/etc/passwd"})
        assert response.status_code == 400

    def test_validation_error_lists_the_offending_field(self, client):
        response = client.post("/api/inference/start", json={"max_frames": 10})
        assert response.status_code == 422
        body = response.json()
        assert body["error"] == "validation_error"
        assert any("source" in e["field"] for e in body["details"]["errors"])

    def test_max_frames_bounds_are_enforced(self, client):
        response = client.post(
            "/api/inference/start", json={"source": "sample:sample_drive.mp4", "max_frames": 0}
        )
        assert response.status_code == 422


class TestUploads:
    def test_upload_and_process_a_video(self, client):
        payload = SAMPLE_VIDEO.read_bytes()
        files = {"file": ("my_clip.mp4", io.BytesIO(payload), "video/mp4")}
        response = client.post("/api/inference/video?autostart=true&max_frames=10", files=files)
        assert response.status_code == 201

        body = response.json()
        assert body["size_bytes"] == len(payload)
        assert body["job_id"]
        # The stored name must be sanitised and prefixed, never the raw input.
        assert body["filename"].endswith("my_clip.mp4")
        assert body["filename"] != "my_clip.mp4"

        final = wait_for_terminal_state(client, body["job_id"])
        assert final["status"] == "completed"

    def test_rejects_an_image_extension(self, client):
        files = {"file": ("photo.png", io.BytesIO(png_bytes()), "image/png")}
        assert client.post("/api/inference/video", files=files).status_code == 415

    def test_rejects_an_empty_upload(self, client):
        files = {"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")}
        response = client.post("/api/inference/video", files=files)
        assert response.status_code == 400
        assert response.json()["error"] == "empty_upload"

    def test_rejects_a_corrupt_video(self, client):
        files = {"file": ("bad.mp4", io.BytesIO(b"\x00\x01garbage" * 200), "video/mp4")}
        response = client.post("/api/inference/video", files=files)
        assert response.status_code == 400

    def test_traversal_filename_is_sanitised(self, client):
        payload = SAMPLE_VIDEO.read_bytes()
        files = {"file": ("../../evil.mp4", io.BytesIO(payload), "video/mp4")}
        response = client.post("/api/inference/video?autostart=false", files=files)
        assert response.status_code == 201
        assert ".." not in response.json()["filename"]


class TestMedia:
    def test_serves_a_sample_clip(self, client):
        response = client.get("/api/media/sample/sample_drive.mp4")
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/mp4"

    def test_unknown_file_returns_404(self, client):
        assert client.get("/api/media/sample/absent.mp4").status_code == 404

    def test_unknown_scheme_returns_404(self, client):
        assert client.get("/api/media/etc/passwd").status_code == 404

    def test_traversal_is_blocked(self, client):
        response = client.get("/api/media/sample/../../../etc/passwd")
        assert response.status_code in (400, 404)
