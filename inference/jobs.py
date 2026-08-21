"""Asynchronous inference job management.

A job wraps one source (video, image sequence, or still) and streams
:class:`~ml.types.FrameEvent` payloads to any number of WebSocket subscribers.

Concurrency model
-----------------
OpenCV decoding and NumPy inference are blocking and release the GIL only
partially, so the per-frame work runs in a thread executor while the event loop
stays free to serve HTTP and WebSocket traffic. Each job owns exactly one worker
thread; ``max_concurrent_jobs`` bounds how many can run at once.

Back-pressure
-------------
Every subscriber has its own bounded queue. A slow client cannot stall the
pipeline or grow memory without limit: when its queue is full the oldest event is
dropped and a counter is incremented, which the client sees as
``dropped_events``. This is the right trade-off for a live view - a stale frame
is worthless, and the alternative (unbounded buffering) is an OOM waiting to
happen on a long clip.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from inference.config import PipelineConfig
from inference.pipeline import PerceptionPipeline
from inference.video import FrameSource, SourceInfo, VideoSourceError, open_source
from ml.types import FrameEvent, RiskLevel

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class JobSummary:
    """Aggregate results, retained after a job finishes."""

    frames_processed: int = 0
    frames_skipped: int = 0
    total_detections: int = 0
    unique_tracks: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    risk_counts: dict[str, int] = field(default_factory=dict)
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_fps: float = 0.0
    lane_detection_rate: float = 0.0
    stage_errors: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames_processed": self.frames_processed,
            "frames_skipped": self.frames_skipped,
            "total_detections": self.total_detections,
            "unique_tracks": self.unique_tracks,
            "class_counts": dict(sorted(self.class_counts.items())),
            "risk_counts": dict(sorted(self.risk_counts.items())),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "mean_fps": round(self.mean_fps, 2),
            "lane_detection_rate": round(self.lane_detection_rate, 4),
            "stage_errors": self.stage_errors,
        }


@dataclass
class Job:
    """State for one inference run."""

    job_id: str
    source_path: str
    status: JobStatus = JobStatus.PENDING
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    source_info: SourceInfo | None = None
    progress: float = 0.0
    summary: JobSummary = field(default_factory=JobSummary)
    demo: bool = False
    mode: str = "classical"
    #: Bounded ring of recent events, for late-joining clients and result export.
    recent_events: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=600))
    #: Risk events worth keeping for the whole run (timeline).
    risk_timeline: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "source": self.source_info.to_dict() if self.source_info else {"path": self.source_path},
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": (
                round(self.finished_at - self.started_at, 3)
                if self.started_at and self.finished_at
                else None
            ),
            "progress": round(self.progress, 4),
            "error": self.error,
            "mode": self.mode,
            "demo": self.demo,
            "summary": self.summary.to_dict(),
        }


class _Subscriber:
    """One WebSocket client's bounded event queue."""

    def __init__(self, maxsize: int) -> None:
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=maxsize)
        self.dropped = 0

    def offer(self, event: dict[str, Any] | None) -> None:
        """Enqueue, dropping the oldest event when full (never blocks)."""
        try:
            self.queue.put_nowait(event)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()
                self.dropped += 1
            with contextlib.suppress(asyncio.QueueFull):
                self.queue.put_nowait(event)


class JobManager:
    """Creates, runs, streams and retires inference jobs."""

    def __init__(
        self,
        pipeline_config: PipelineConfig | None = None,
        *,
        max_concurrent_jobs: int = 2,
        max_queue_size: int = 32,
        job_timeout_seconds: float = 1800.0,
        retain_jobs: int = 50,
    ) -> None:
        self.pipeline_config = pipeline_config or PipelineConfig()
        self.max_concurrent_jobs = max(1, max_concurrent_jobs)
        self.max_queue_size = max(1, max_queue_size)
        self.job_timeout_seconds = job_timeout_seconds
        self.retain_jobs = max(1, retain_jobs)

        self._jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._subscribers: dict[str, list[_Subscriber]] = {}
        self._cancelled: set[str] = set()
        self._lock = asyncio.Lock()
        #: A single warm pipeline used for one-shot image inference.
        self._shared_pipeline: PerceptionPipeline | None = None

    # ----------------------------------------------------------- lifecycle

    @property
    def shared_pipeline(self) -> PerceptionPipeline:
        """Lazily-built pipeline for synchronous single-image requests."""
        if self._shared_pipeline is None:
            self._shared_pipeline = PerceptionPipeline(self.pipeline_config)
        return self._shared_pipeline

    @property
    def active_job_count(self) -> int:
        return len([j for j in self._jobs.values() if j.status is JobStatus.RUNNING])

    def list_jobs(self) -> list[dict[str, Any]]:
        return [job.to_dict() for job in sorted(
            self._jobs.values(), key=lambda j: j.created_at, reverse=True
        )]

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    async def shutdown(self) -> None:
        """Cancel every running job and release pipeline resources."""
        for job_id in list(self._tasks):
            await self.stop(job_id)
        if self._shared_pipeline is not None:
            self._shared_pipeline.close()
            self._shared_pipeline = None

    # -------------------------------------------------------------- create

    async def create(
        self,
        source_path: str | Path,
        *,
        max_frames: int | None = None,
        fps: float = 10.0,
    ) -> Job:
        """Validate a source and register a job without starting it."""
        async with self._lock:
            if self.active_job_count >= self.max_concurrent_jobs:
                raise RuntimeError(
                    f"maximum concurrent jobs reached ({self.max_concurrent_jobs}); "
                    "stop a running job or retry shortly"
                )

            # Probe eagerly so a bad file fails at creation with a clear error,
            # rather than mid-stream once a client has already connected.
            source: FrameSource = open_source(source_path, fps=fps, max_frames=max_frames)
            try:
                info = source.info()
            finally:
                source.release()

            job = Job(
                job_id=uuid.uuid4().hex[:16],
                source_path=str(source_path),
                source_info=info,
                mode=self.pipeline_config.mode.value,
                demo=self.pipeline_config.is_demo,
            )
            self._jobs[job.job_id] = job
            self._subscribers[job.job_id] = []
            self._retire_old_jobs()
            logger.info("created job %s for %s", job.job_id, source_path)
            return job

    def _retire_old_jobs(self) -> None:
        """Drop the oldest finished jobs beyond the retention limit."""
        finished = [
            j for j in self._jobs.values()
            if j.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)
        ]
        if len(finished) <= self.retain_jobs:
            return
        finished.sort(key=lambda j: j.finished_at or j.created_at)
        for job in finished[: len(finished) - self.retain_jobs]:
            self._jobs.pop(job.job_id, None)
            self._subscribers.pop(job.job_id, None)

    # --------------------------------------------------------------- start

    async def start(
        self, job_id: str, *, max_frames: int | None = None, fps: float = 10.0
    ) -> Job:
        """Begin processing a registered job."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job: {job_id}")
        if job.status is JobStatus.RUNNING:
            return job
        if job_id in self._tasks and not self._tasks[job_id].done():
            return job

        self._cancelled.discard(job_id)
        job.status = JobStatus.RUNNING
        job.started_at = time.time()
        job.error = None

        task = asyncio.create_task(self._run(job, max_frames=max_frames, fps=fps))
        self._tasks[job_id] = task
        return job

    async def stop(self, job_id: str) -> Job:
        """Request cancellation and wait briefly for the worker to wind down."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job: {job_id}")

        self._cancelled.add(job_id)
        task = self._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
            # Bounded wait. The worker may be inside a blocking OpenCV decode in
            # a thread, which cancellation cannot interrupt; the cancel flag is
            # already set, so the job will wind down on its own. Blocking the
            # caller past this point buys nothing and stalls the API.
            with contextlib.suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), timeout=2.0)

        if job.status is JobStatus.RUNNING:
            job.status = JobStatus.CANCELLED
            job.finished_at = time.time()
        self._broadcast(job_id, None)
        return job

    # ----------------------------------------------------------- streaming

    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        """Yield events for a job until it finishes or the consumer stops.

        Late subscribers immediately receive a short replay of recent events so
        the dashboard is populated the moment it connects, rather than waiting
        for the next frame.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id}")

        subscriber = _Subscriber(self.max_queue_size)
        self._subscribers.setdefault(job_id, []).append(subscriber)

        try:
            for event in list(self._jobs[job_id].recent_events)[-5:]:
                subscriber.offer(event)

            job = self._jobs[job_id]
            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                subscriber.offer(None)

            while True:
                event = await subscriber.queue.get()
                if event is None:
                    break
                if subscriber.dropped:
                    event = {**event, "dropped_events": subscriber.dropped}
                yield event
        finally:
            subscribers = self._subscribers.get(job_id, [])
            if subscriber in subscribers:
                subscribers.remove(subscriber)

    def _broadcast(self, job_id: str, event: dict[str, Any] | None) -> None:
        for subscriber in self._subscribers.get(job_id, []):
            subscriber.offer(event)

    # -------------------------------------------------------------- worker

    async def _run(self, job: Job, *, max_frames: int | None, fps: float) -> None:
        """Drive the pipeline over the job's source."""
        loop = asyncio.get_running_loop()
        pipeline = PerceptionPipeline(self.pipeline_config)
        source: FrameSource | None = None
        latencies: list[float] = []
        track_ids: set[int] = set()
        lane_hits = 0
        started = time.perf_counter()

        try:
            source = open_source(job.source_path, fps=fps, max_frames=max_frames)
            job.source_info = source.info()
            total_frames = job.source_info.frame_count or 0

            # Warm up off the event loop; it can take seconds with real weights.
            await loop.run_in_executor(None, pipeline.warmup)

            frame_iterator = source.frames()

            while True:
                if job.job_id in self._cancelled:
                    job.status = JobStatus.CANCELLED
                    break
                if time.perf_counter() - started > self.job_timeout_seconds:
                    raise TimeoutError(
                        f"job exceeded the {self.job_timeout_seconds:.0f}s time limit"
                    )

                frame = await loop.run_in_executor(None, lambda: next(frame_iterator, None))
                if frame is None:
                    break

                if not pipeline.should_process(frame.index):
                    job.summary.frames_skipped += 1
                    continue

                event: FrameEvent = await loop.run_in_executor(
                    None, pipeline.process_frame, frame.image, frame.index, frame.timestamp
                )
                payload = event.to_dict()

                # --- accumulate summary state
                job.summary.frames_processed += 1
                job.summary.total_detections += len(event.objects)
                latencies.append(event.latency_ms)
                for detection in event.objects:
                    job.summary.class_counts[detection.class_name] = (
                        job.summary.class_counts.get(detection.class_name, 0) + 1
                    )
                for track in event.tracks:
                    if track.confirmed:
                        track_ids.add(track.track_id)
                if not event.lanes.degraded and event.lanes.lanes:
                    lane_hits += 1
                level = event.risk.level.value
                job.summary.risk_counts[level] = job.summary.risk_counts.get(level, 0) + 1
                if event.risk.level in (RiskLevel.MEDIUM, RiskLevel.HIGH):
                    job.risk_timeline.append(event.risk.to_dict())
                    if len(job.risk_timeline) > 2000:
                        job.risk_timeline = job.risk_timeline[-2000:]

                if total_frames > 0:
                    job.progress = min(1.0, (frame.index + 1) / total_frames)

                job.recent_events.append(payload)
                self._broadcast(job.job_id, payload)

                # Yield to the loop so WebSocket writes actually flush.
                await asyncio.sleep(0)

            if job.status is not JobStatus.CANCELLED:
                job.status = JobStatus.COMPLETED
                job.progress = 1.0

        except asyncio.CancelledError:
            job.status = JobStatus.CANCELLED
            raise
        except (VideoSourceError, TimeoutError) as exc:
            job.status = JobStatus.FAILED
            job.error = str(exc)
            logger.warning("job %s failed: %s", job.job_id, exc)
        except Exception as exc:
            job.status = JobStatus.FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            logger.exception("job %s crashed", job.job_id)
        finally:
            job.finished_at = time.time()
            job.summary.unique_tracks = len(track_ids)
            job.summary.stage_errors = pipeline.stats().get("stage_errors", 0)
            if latencies:
                ordered = sorted(latencies)
                job.summary.mean_latency_ms = sum(ordered) / len(ordered)
                job.summary.p95_latency_ms = ordered[int(0.95 * (len(ordered) - 1))]
            elapsed = time.perf_counter() - started
            if elapsed > 0:
                job.summary.mean_fps = job.summary.frames_processed / elapsed
            if job.summary.frames_processed:
                job.summary.lane_detection_rate = lane_hits / job.summary.frames_processed

            if source is not None:
                # Release on the executor, not the event loop: it may have to
                # wait for an in-flight decode to finish, and blocking the loop
                # would stall every other request while it does.
                with contextlib.suppress(Exception):
                    await loop.run_in_executor(None, source.release)
            pipeline.close()
            self._broadcast(job.job_id, None)
            self._tasks.pop(job.job_id, None)
            logger.info(
                "job %s finished: status=%s frames=%d",
                job.job_id, job.status.value, job.summary.frames_processed,
            )

    # -------------------------------------------------------------- results

    def results(self, job_id: str, *, limit: int = 200) -> dict[str, Any]:
        """Exportable results for a job."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job: {job_id}")
        events = list(job.recent_events)
        return {
            **job.to_dict(),
            "events": events[-limit:],
            "events_returned": min(len(events), limit),
            "events_available": len(events),
            "risk_timeline": job.risk_timeline[-limit:],
            "disclaimer": "Research / Simulation Only - Not for Real-World Driving",
        }
