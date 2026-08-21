"""Shared fixtures for integration tests.

Three decisions worth explaining:

* **Demo mode is forced for these tests.** What the API and WebSocket suites
  assert is the *contract* - status codes, payload shape, streaming order,
  error handling - not detector accuracy. Running the classical CV stack for
  every frame of every test makes the suite minutes long and its runtime
  dependent on the host's CPU. The classical path is exercised directly in
  ``test_pipeline.py``, where it belongs.

* **One client for the whole session.** ``app`` is a module-level singleton, so
  every ``TestClient`` shares the same ``AppState`` and ``JobManager``. A
  per-module client would not isolate anything; it would just run startup and
  shutdown repeatedly against shared state.

* **Jobs are stopped after every test.** A test that leaves a job running steals
  a concurrency slot from the next one, which then fails with 429 or waits for
  capacity. Cleaning up keeps the tests order-independent.

The environment must be configured *before* ``app.main`` is imported, because
settings are read and cached at import time.
"""

from __future__ import annotations

import os

# --- must happen before any app import -------------------------------------
os.environ.setdefault("AVP_INFERENCE_MODE", "demo")
os.environ.setdefault("AVP_MAX_CONCURRENT_JOBS", "4")
os.environ.setdefault("AVP_LOG_LEVEL", "WARNING")
os.environ.setdefault("AVP_ENV", "test")

import contextlib
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = REPO_ROOT / "datasets" / "sample" / "sample_drive.mp4"


@pytest.fixture(scope="session", autouse=True)
def ensure_sample_video() -> Path:
    """Generate the bundled sample clip once, if it is missing."""
    if not SAMPLE_VIDEO.exists():
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "make_sample_video.py")],
            check=False,
            capture_output=True,
            cwd=REPO_ROOT,
        )
    if not SAMPLE_VIDEO.exists():
        pytest.skip("sample video could not be generated")
    return SAMPLE_VIDEO


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def stop_jobs_after_each_test(client: TestClient) -> Iterator[None]:
    """Cancel anything still running so the next test starts with a free slot."""
    yield
    try:
        jobs = client.get("/api/inference/jobs").json()
    except Exception:
        return
    for job in jobs:
        if job.get("status") == "running":
            with contextlib.suppress(Exception):
                client.post("/api/inference/stop", json={"job_id": job["job_id"]})
