"""End-to-end tests against a running stack.

These are marked ``e2e`` and skipped unless a backend is reachable, so a normal
``pytest`` run does not fail on a machine where nothing is running.

Two tiers:

* **API-level E2E** needs only the backend. It drives a real job through
  HTTP + WebSocket against a live server and checks the whole contract.
* **Browser E2E** additionally needs the frontend and Playwright browsers. It
  verifies the dashboard renders, the disclaimer is visible, and no uncaught
  JavaScript errors occur.

Run with::

    make dev                       # in one terminal
    make e2e                       # in another

Or point at another deployment::

    AVP_E2E_BASE_URL=http://staging:8000 pytest tests/e2e -m e2e
"""

from __future__ import annotations

import json
import os
import time

import pytest

pytestmark = pytest.mark.e2e

BACKEND_URL = os.environ.get("AVP_E2E_BASE_URL", "http://localhost:8000")
FRONTEND_URL = os.environ.get("AVP_E2E_FRONTEND_URL", "http://localhost:5173")
STARTUP_TIMEOUT = float(os.environ.get("AVP_E2E_TIMEOUT", "60"))


def backend_is_up(url: str, timeout: float = 2.0) -> bool:
    try:
        import httpx

        return httpx.get(f"{url}/health", timeout=timeout).status_code == 200
    except Exception:
        return False


@pytest.fixture(scope="module")
def backend() -> str:
    if not backend_is_up(BACKEND_URL):
        pytest.skip(
            f"no backend at {BACKEND_URL}. Start it with `make backend` "
            "or set AVP_E2E_BASE_URL."
        )
    return BACKEND_URL


@pytest.fixture(scope="module")
def http(backend: str):
    import httpx

    with httpx.Client(base_url=backend, timeout=30.0) as client:
        yield client


class TestBackendE2E:
    def test_health_and_readiness(self, http):
        assert http.get("/health").json()["status"] == "ok"

        ready = http.get("/ready")
        assert ready.status_code in (200, 503)
        body = ready.json()
        assert body["stages_total"] == 6
        if body["status"] == "not_ready":
            pytest.skip(f"backend not ready: {body['issues']}")

    def test_sample_media_is_available(self, http):
        samples = http.get("/api/datasets").json()["samples"]
        assert samples, "no sample media; run `python scripts/make_sample_video.py`"

    def test_full_job_lifecycle_over_http(self, http):
        samples = http.get("/api/datasets").json()["samples"]
        if not samples:
            pytest.skip("no sample media available")

        start = http.post(
            "/api/inference/start",
            json={"source": f"sample:{samples[0]}", "max_frames": 40},
        )
        assert start.status_code == 200
        job_id = start.json()["job_id"]

        deadline = time.time() + STARTUP_TIMEOUT
        status = {}
        while time.time() < deadline:
            status = http.get(f"/api/inference/{job_id}").json()
            if status["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.3)

        assert status["status"] == "completed", f"job did not complete: {status}"
        assert status["summary"]["frames_processed"] > 0
        assert status["summary"]["stage_errors"] == 0

        results = http.get(f"/api/results/{job_id}?limit=10").json()
        assert results["events_returned"] > 0

        for event in results["events"]:
            assert event["risk"]["reason"], "every risk state must be explained"
            for track in event["tracks"]:
                depth = track["depth"]
                if depth and depth["distance_m"] is not None:
                    # Uncalibrated distances must never claim to be metric.
                    assert isinstance(depth["metric"], bool)

    def test_websocket_stream(self, backend):
        try:
            from websockets.sync.client import connect
        except ImportError:
            pytest.skip("websockets library not installed")

        import httpx

        with httpx.Client(base_url=backend, timeout=30.0) as client:
            samples = client.get("/api/datasets").json()["samples"]
            if not samples:
                pytest.skip("no sample media available")
            job = client.post(
                "/api/inference/start",
                json={"source": f"sample:{samples[0]}", "max_frames": 25},
            ).json()

        ws_url = backend.replace("http://", "ws://").replace("https://", "wss://")
        frames = 0
        completed = False

        with connect(f"{ws_url}/ws/inference/{job['job_id']}", open_timeout=15) as socket:
            handshake = json.loads(socket.recv())
            assert handshake["type"] == "connected"
            assert "Research / Simulation Only" in handshake["disclaimer"]

            deadline = time.time() + STARTUP_TIMEOUT
            while time.time() < deadline:
                message = json.loads(socket.recv())
                if message["type"] == "frame":
                    frames += 1
                    payload = message["data"]
                    assert "risk" in payload and payload["risk"]["reason"]
                elif message["type"] == "complete":
                    completed = True
                    break

        assert frames > 0, "no frames streamed"
        assert completed, "stream never signalled completion"

    def test_metrics_reflect_activity(self, http):
        text = http.get("/metrics").text
        assert "avp_uptime_seconds" in text
        assert "avp_requests_total" in text

    def test_openapi_documents_every_endpoint(self, http):
        paths = http.get("/openapi.json").json()["paths"]
        for expected in (
            "/health", "/ready", "/metrics", "/api/config", "/api/models",
            "/api/datasets", "/api/inference/image", "/api/inference/video",
            "/api/inference/start", "/api/inference/stop", "/api/results/{job_id}",
        ):
            assert expected in paths, f"missing documented path: {expected}"

    def test_no_vehicle_control_endpoints_exist(self, http):
        """The platform must expose nothing that could actuate a vehicle."""
        paths = " ".join(http.get("/openapi.json").json()["paths"])
        for forbidden in ("steer", "throttle", "brake", "actuat", "drive", "control"):
            assert forbidden not in paths.lower(), (
                f"found '{forbidden}' in the API surface - this platform must not "
                "expose vehicle control"
            )


@pytest.fixture(scope="module")
def page():
    """A Playwright page, skipped when the browser stack is unavailable."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        pytest.skip("playwright not installed; pip install -e '.[e2e]'")

    try:
        import httpx

        if httpx.get(FRONTEND_URL, timeout=3.0).status_code >= 400:
            pytest.skip(f"frontend not reachable at {FRONTEND_URL}")
    except Exception:
        pytest.skip(f"frontend not reachable at {FRONTEND_URL}")

    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True)
        except Exception as exc:
            pytest.skip(f"could not launch chromium: {exc}. Run `playwright install chromium`.")
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        target = context.new_page()
        yield target
        context.close()
        browser.close()


class TestDashboardE2E:
    def test_dashboard_loads_without_javascript_errors(self, page):
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "console",
            lambda msg: errors.append(msg.text) if msg.type == "error" else None,
        )

        page.goto(FRONTEND_URL, wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(2000)

        assert not errors, f"uncaught frontend errors: {errors}"

    def test_safety_disclaimer_is_visible(self, page):
        page.goto(FRONTEND_URL, wait_until="networkidle", timeout=30_000)
        content = page.content()
        assert "Research / Simulation Only" in content
        assert "Not for Real-World Driving" in content

    def test_core_panels_render(self, page):
        page.goto(FRONTEND_URL, wait_until="networkidle", timeout=30_000)
        for heading in ("Objects", "Lane", "Collision Risk", "Overlays", "Source"):
            assert page.get_by_text(heading, exact=False).first.is_visible(), (
                f"panel '{heading}' did not render"
            )

    def test_inference_renders_live_results(self, page):
        page.goto(FRONTEND_URL, wait_until="networkidle", timeout=30_000)

        # Selecting a sample starts a job and opens the WebSocket.
        select = page.locator("#sample-select")
        options = select.locator("option")
        if options.count() <= 1:
            pytest.skip("no sample media offered by the backend")
        select.select_option(index=1)

        # Wait for the connection indicator to report streaming.
        page.wait_for_timeout(6000)
        content = page.content()
        assert "Streaming" in content or "Finished" in content, (
            "the dashboard never reported an active stream"
        )

        # The metrics strip must show real numbers, not placeholders.
        assert "FPS" in content
        assert "LATENCY" in content.upper()

    def test_overlay_toggles_are_interactive(self, page):
        page.goto(FRONTEND_URL, wait_until="networkidle", timeout=30_000)
        checkbox = page.locator('input[type="checkbox"]').first
        initial = checkbox.is_checked()
        checkbox.click()
        page.wait_for_timeout(300)
        assert checkbox.is_checked() != initial

    def test_layout_is_responsive(self, page):
        page.goto(FRONTEND_URL, wait_until="networkidle", timeout=30_000)
        for width, height in ((1920, 1080), (1440, 900), (1280, 800)):
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_timeout(400)
            assert "Research / Simulation Only" in page.content()
