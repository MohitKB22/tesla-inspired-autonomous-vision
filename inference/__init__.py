"""Inference orchestration: configuration, pipeline, frame sources and jobs.

This layer sits between the ML stages and the web API. It owns everything about
*running* perception - resolution handling, timing, stage isolation, job
lifecycle, streaming and back-pressure - while ``ml`` owns the algorithms and
``apps.backend`` owns HTTP concerns.
"""

from __future__ import annotations

from inference.config import PipelineConfig, build_pipeline_config
from inference.jobs import Job, JobManager, JobStatus, JobSummary
from inference.pipeline import PerceptionPipeline
from inference.video import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    Frame,
    FrameSource,
    ImageSequenceSource,
    SingleImageSource,
    SourceInfo,
    VideoFileSource,
    VideoSourceError,
    decode_image_bytes,
    open_source,
)

__all__ = [
    "IMAGE_EXTENSIONS",
    "VIDEO_EXTENSIONS",
    "Frame",
    "FrameSource",
    "ImageSequenceSource",
    "Job",
    "JobManager",
    "JobStatus",
    "JobSummary",
    "PerceptionPipeline",
    "PipelineConfig",
    "SingleImageSource",
    "SourceInfo",
    "VideoFileSource",
    "VideoSourceError",
    "build_pipeline_config",
    "decode_image_bytes",
    "open_source",
]
