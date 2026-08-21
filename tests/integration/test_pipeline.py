"""Integration tests for the perception pipeline and frame sources.

Covers the edge cases the specification calls out explicitly: empty video,
corrupted video, unsupported format, zero detections, low-light frames, missing
model, dropped frames, and very large inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from inference.config import PipelineConfig
from inference.pipeline import PerceptionPipeline
from inference.video import (
    ImageSequenceSource,
    SingleImageSource,
    VideoFileSource,
    VideoSourceError,
    decode_image_bytes,
    open_source,
)
from ml.types import InferenceMode, RiskLevel


class TestFrameSources:
    def test_reads_a_video_end_to_end(self, sample_video: Path):
        with VideoFileSource(sample_video) as source:
            info = source.info()
            assert info.width == 320 and info.height == 192
            assert info.fps > 0
            frames = list(source.frames())
        assert len(frames) >= 15
        assert [f.index for f in frames] == sorted(f.index for f in frames)

    def test_respects_max_frames(self, sample_video: Path):
        with VideoFileSource(sample_video, max_frames=5) as source:
            assert len(list(source.frames())) <= 5

    def test_missing_file(self, tmp_path: Path):
        with pytest.raises(VideoSourceError, match="not found"):
            VideoFileSource(tmp_path / "absent.mp4")

    def test_empty_file(self, empty_video: Path):
        with pytest.raises(VideoSourceError, match="empty"):
            VideoFileSource(empty_video)

    def test_corrupt_file_fails_with_a_clear_message(self, corrupt_video: Path):
        with pytest.raises(VideoSourceError, match="could not open"):
            VideoFileSource(corrupt_video).info()

    def test_unsupported_extension(self, tmp_path: Path):
        path = tmp_path / "notes.txt"
        path.write_text("hello")
        with pytest.raises(VideoSourceError, match="unsupported"):
            open_source(path)

    def test_image_sequence(self, tmp_path: Path):
        import cv2

        directory = tmp_path / "frames"
        directory.mkdir()
        for index in range(4):
            cv2.imwrite(
                str(directory / f"{index:03d}.png"),
                np.full((64, 96, 3), 40 + index * 10, dtype=np.uint8),
            )

        with ImageSequenceSource(directory, fps=5.0) as source:
            info = source.info()
            assert info.frame_count == 4
            frames = list(source.frames())
        assert len(frames) == 4
        assert frames[1].timestamp == pytest.approx(0.2)

    def test_empty_directory(self, tmp_path: Path):
        directory = tmp_path / "nothing"
        directory.mkdir()
        with pytest.raises(VideoSourceError, match="no images"):
            ImageSequenceSource(directory)

    def test_single_image(self, tmp_path: Path):
        import cv2

        path = tmp_path / "still.png"
        cv2.imwrite(str(path), np.full((100, 200, 3), 90, dtype=np.uint8))
        with SingleImageSource(path) as source:
            assert source.info().frame_count == 1
            assert len(list(source.frames())) == 1

    def test_decode_image_bytes_rejects_garbage(self):
        with pytest.raises(VideoSourceError, match="could not decode"):
            decode_image_bytes(b"not an image")

    def test_decode_image_bytes_rejects_empty(self):
        with pytest.raises(VideoSourceError, match="empty"):
            decode_image_bytes(b"")

    def test_release_is_idempotent(self, sample_video: Path):
        source = VideoFileSource(sample_video)
        source.info()
        source.release()
        source.release()   # must not raise


class TestPipeline:
    def test_processes_a_frame_and_returns_a_complete_event(self, road_frame):
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.CLASSICAL))
        try:
            event = pipeline.process_frame(road_frame, 0, 0.0)
        finally:
            pipeline.close()

        assert event.frame_id == 0
        assert event.width == 640 and event.height == 384
        assert event.risk.reason
        assert event.timings.total_ms > 0
        assert isinstance(event.to_dict(), dict)

    def test_rejects_an_empty_frame(self):
        pipeline = PerceptionPipeline()
        with pytest.raises(ValueError, match="empty frame"):
            pipeline.process_frame(np.zeros((0, 0, 3), dtype=np.uint8))
        pipeline.close()

    def test_zero_detections_is_handled_gracefully(self, blank_frame):
        """A featureless frame must produce a valid, empty event - not a crash."""
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.CLASSICAL))
        try:
            event = pipeline.process_frame(blank_frame, 0, 0.0)
        finally:
            pipeline.close()

        assert event.objects == []
        assert event.tracks == []
        assert event.risk.level in (RiskLevel.LOW, RiskLevel.UNKNOWN)
        assert event.risk.reason

    def test_low_light_frame_does_not_crash(self):
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.CLASSICAL))
        try:
            event = pipeline.process_frame(
                np.full((384, 640, 3), 6, dtype=np.uint8), 0, 0.0
            )
        finally:
            pipeline.close()
        assert event.risk.reason

    def test_coordinates_are_rescaled_to_the_source_frame(self):
        """Inference runs at 640x384; output must be in the source's own space."""
        config = PipelineConfig(mode=InferenceMode.DEMO, input_width=320, input_height=192)
        pipeline = PerceptionPipeline(config)
        try:
            source = np.full((720, 1280, 3), 90, dtype=np.uint8)
            event = pipeline.process_frame(source, 0, 0.0)
        finally:
            pipeline.close()

        assert event.width == 1280 and event.height == 720
        for detection in event.objects:
            assert 0 <= detection.bbox.x2 <= 1280
            assert 0 <= detection.bbox.y2 <= 720
        # With a 4x scale-up, at least one box should exceed the working width.
        assert any(d.bbox.x2 > 320 for d in event.objects)

    def test_frame_skipping(self):
        pipeline = PerceptionPipeline(PipelineConfig(frame_skip=2))
        try:
            processed = [i for i in range(12) if pipeline.should_process(i)]
        finally:
            pipeline.close()
        assert processed == [0, 3, 6, 9]

    def test_tracks_persist_across_frames(self):
        config = PipelineConfig(mode=InferenceMode.DEMO)
        pipeline = PerceptionPipeline(config)
        try:
            frame = np.full((384, 640, 3), 90, dtype=np.uint8)
            ids_seen: set[int] = set()
            for index in range(12):
                event = pipeline.process_frame(frame, index, index / 25)
                ids_seen.update(t.track_id for t in event.tracks if t.confirmed)
        finally:
            pipeline.close()
        # The demo scene has 7 actors; IDs should be stable, not one per frame.
        assert 0 < len(ids_seen) <= 15

    def test_reset_clears_temporal_state(self):
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.DEMO))
        try:
            frame = np.full((384, 640, 3), 90, dtype=np.uint8)
            for index in range(8):
                pipeline.process_frame(frame, index, index / 25)
            pipeline.reset()
            assert pipeline.stats()["frames_processed"] == 0
            event = pipeline.process_frame(frame, 0, 0.0)
            assert all(t.age <= 1 for t in event.tracks)
        finally:
            pipeline.close()

    def test_demo_mode_flags_every_event(self):
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.DEMO))
        try:
            event = pipeline.process_frame(
                np.full((384, 640, 3), 90, dtype=np.uint8), 0, 0.0
            )
        finally:
            pipeline.close()
        assert event.demo is True
        assert event.to_dict()["demo"] is True

    def test_classical_mode_is_never_flagged_demo(self, road_frame):
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.CLASSICAL))
        try:
            event = pipeline.process_frame(road_frame, 0, 0.0)
        finally:
            pipeline.close()
        assert event.demo is False

    def test_missing_model_degrades_rather_than_crashing(self):
        config = PipelineConfig(mode=InferenceMode.REAL, strict_models=False)
        config.detection.weights_path = "/nonexistent/weights.pt"
        pipeline = PerceptionPipeline(config)
        try:
            info = {i.stage: i for i in pipeline.model_info()}
            assert info["detection"].available
            assert info["detection"].degraded_from == "real"
            event = pipeline.process_frame(
                np.full((384, 640, 3), 90, dtype=np.uint8), 0, 0.0
            )
            assert event is not None
        finally:
            pipeline.close()

    def test_stats_report_latency_percentiles(self, road_frame):
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.CLASSICAL))
        try:
            for index in range(12):
                pipeline.process_frame(road_frame, index, index / 25)
            stats = pipeline.stats()
        finally:
            pipeline.close()

        assert stats["frames_processed"] == 12
        assert stats["latency_ms_p50"] > 0
        assert stats["latency_ms_p95"] >= stats["latency_ms_p50"]
        assert stats["stage_errors"] == 0

    def test_large_frame_is_handled(self):
        """A 4K frame must be downscaled, not processed at full size."""
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.DEMO))
        try:
            event = pipeline.process_frame(
                np.full((2160, 3840, 3), 90, dtype=np.uint8), 0, 0.0
            )
        finally:
            pipeline.close()
        assert event.width == 3840
        assert event.timings.total_ms < 5000

    def test_grayscale_and_rgba_inputs_are_normalised(self):
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.CLASSICAL))
        try:
            gray = pipeline.process_frame(np.full((384, 640), 90, dtype=np.uint8), 0, 0.0)
            rgba = pipeline.process_frame(np.full((384, 640, 4), 90, dtype=np.uint8), 1, 0.04)
        finally:
            pipeline.close()
        assert gray.width == 640 and rgba.width == 640

    def test_model_info_covers_every_stage(self):
        pipeline = PerceptionPipeline()
        try:
            stages = {info.stage for info in pipeline.model_info()}
        finally:
            pipeline.close()
        assert stages == {"detection", "lanes", "traffic_signs", "depth", "tracking", "risk"}


class TestEndToEndOnSample:
    @pytest.fixture(autouse=True)
    def sample(self) -> Path:
        path = Path(__file__).resolve().parents[2] / "datasets" / "sample" / "sample_drive.mp4"
        if not path.exists():
            pytest.skip("sample video not generated")
        return path

    def test_full_run_over_the_sample_clip(self, sample: Path):
        pipeline = PerceptionPipeline(PipelineConfig(mode=InferenceMode.CLASSICAL))
        source = open_source(sample, max_frames=60)
        detections = 0
        lane_frames = 0
        frames = 0

        try:
            for frame in source.frames():
                event = pipeline.process_frame(frame.image, frame.index, frame.timestamp)
                frames += 1
                detections += len(event.objects)
                if not event.lanes.degraded:
                    lane_frames += 1
                assert event.risk.reason
        finally:
            source.release()
            stats = pipeline.stats()
            pipeline.close()

        assert frames >= 50
        assert detections > 0, "the classical detector found nothing at all"
        assert lane_frames > 0, "lane detection never succeeded on the sample"
        assert stats["stage_errors"] == 0
