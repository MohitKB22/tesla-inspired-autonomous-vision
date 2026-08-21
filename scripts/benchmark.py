#!/usr/bin/env python3
"""Benchmark the perception pipeline.

Measures end-to-end and per-stage latency, throughput and peak memory over a
video, and writes both a JSON record and a readable summary.

Two things this does that a naive timing loop does not:

* **Discards warmup frames.** The first frames include lazy allocation, cache
  misses and (for the classical detector) background-model burn-in. Including
  them understates steady-state throughput.
* **Reports percentiles, not just the mean.** A pipeline with a 12 ms mean and a
  90 ms p99 will visibly stutter; the mean alone hides that entirely.

Usage::

    python scripts/benchmark.py --video datasets/sample/sample_drive.mp4 --frames 300
    python scripts/benchmark.py --mode demo --frames 200 --out reports/
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.config import PipelineConfig  # noqa: E402
from inference.pipeline import PerceptionPipeline  # noqa: E402
from inference.video import open_source  # noqa: E402
from ml.types import InferenceMode  # noqa: E402


@dataclass
class StageSamples:
    """Latency samples per pipeline stage, in milliseconds."""

    detection: list[float] = field(default_factory=list)
    lanes: list[float] = field(default_factory=list)
    signs: list[float] = field(default_factory=list)
    depth: list[float] = field(default_factory=list)
    tracking: list[float] = field(default_factory=list)
    risk: list[float] = field(default_factory=list)
    total: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            name: _describe(getattr(self, name))
            for name in ("detection", "lanes", "signs", "depth", "tracking", "risk", "total")
        }


def _describe(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    ordered = sorted(samples)
    return {
        "mean": round(statistics.fmean(ordered), 3),
        "p50": round(_percentile(ordered, 50), 3),
        "p95": round(_percentile(ordered, 95), 3),
        "p99": round(_percentile(ordered, 99), 3),
        "max": round(ordered[-1], 3),
    }


def _percentile(ordered: list[float], percentile: float) -> float:
    index = round((percentile / 100.0) * (len(ordered) - 1))
    return ordered[max(0, min(index, len(ordered) - 1))]


def peak_memory_mb() -> float | None:
    """Peak RSS in MB, or None where the platform does not expose it."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes; macOS reports bytes.
        return peak / 1024 if sys.platform != "darwin" else peak / (1024 * 1024)
    except (ImportError, AttributeError):
        return None


def run_benchmark(
    video: Path,
    *,
    mode: InferenceMode,
    frames: int,
    warmup: int,
    width: int,
    height: int,
    frame_skip: int,
) -> dict[str, Any]:
    """Run the pipeline and collect timing statistics."""
    config = PipelineConfig(
        mode=mode, input_width=width, input_height=height, frame_skip=frame_skip
    )
    pipeline = PerceptionPipeline(config)

    print(f"Backends: {', '.join(f'{i.stage}={i.backend}' for i in pipeline.model_info())}")
    print(f"Warming up ({warmup} frames discarded)…")

    source = open_source(video)
    info = source.info()
    samples = StageSamples()
    detections = 0
    processed = 0
    started: float | None = None

    try:
        pipeline.warmup()
        for frame in source.frames():
            if processed >= frames + warmup:
                break
            if not pipeline.should_process(frame.index):
                continue

            event = pipeline.process_frame(frame.image, frame.index, frame.timestamp)
            processed += 1

            # Steady-state measurement starts only after the warmup window.
            if processed <= warmup:
                continue
            if started is None:
                started = time.perf_counter()
                print(f"Measuring {frames} frames…")

            timings = event.timings
            samples.detection.append(timings.detection_ms)
            samples.lanes.append(timings.lanes_ms)
            samples.signs.append(timings.signs_ms)
            samples.depth.append(timings.depth_ms)
            samples.tracking.append(timings.tracking_ms)
            samples.risk.append(timings.risk_ms)
            samples.total.append(timings.total_ms)
            detections += len(event.objects)
    finally:
        source.release()
        pipeline.close()

    elapsed = (time.perf_counter() - started) if started else 0.0
    measured = len(samples.total)

    return {
        "context": {
            "video": str(video),
            "source": info.to_dict(),
            "mode": mode.value,
            "device": config.device,
            "input_size": [width, height],
            "frame_skip": frame_skip,
            "warmup_frames": warmup,
            "measured_frames": measured,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        },
        "throughput": {
            "fps": round(measured / elapsed, 2) if elapsed > 0 else 0.0,
            "wall_seconds": round(elapsed, 3),
            "realtime_factor": (
                round((measured / elapsed) / info.fps, 2) if elapsed > 0 and info.fps else None
            ),
        },
        "latency_ms": samples.summary(),
        "detections": {
            "total": detections,
            "per_frame": round(detections / measured, 2) if measured else 0.0,
        },
        "memory": {"peak_rss_mb": peak_memory_mb()},
        "pipeline_stats": pipeline.stats(),
        "disclaimer": "Research / Simulation Only - Not for Real-World Driving",
    }


def print_summary(result: dict[str, Any]) -> None:
    context = result["context"]
    throughput = result["throughput"]
    latency = result["latency_ms"]

    print()
    print("=" * 62)
    print("  BENCHMARK RESULT")
    print("=" * 62)
    print(f"  Mode            {context['mode']} on {context['device']}")
    print(f"  Resolution      {context['input_size'][0]}x{context['input_size'][1]}")
    print(f"  Frames measured {context['measured_frames']} (after {context['warmup_frames']} warmup)")
    print()
    print(f"  Throughput      {throughput['fps']:.1f} FPS")
    if throughput["realtime_factor"]:
        print(f"  Realtime factor {throughput['realtime_factor']:.2f}x source rate")
    print()
    print("  Latency (ms)      mean     p50     p95     p99     max")
    print("  " + "-" * 54)
    for stage in ("detection", "lanes", "signs", "depth", "tracking", "risk", "total"):
        s = latency[stage]
        marker = "*" if stage == "total" else " "
        print(
            f" {marker}{stage:<14} {s['mean']:>7.2f} {s['p50']:>7.2f} "
            f"{s['p95']:>7.2f} {s['p99']:>7.2f} {s['max']:>7.2f}"
        )
    print()
    print(f"  Detections      {result['detections']['per_frame']:.1f} per frame")
    memory = result["memory"]["peak_rss_mb"]
    if memory:
        print(f"  Peak RSS        {memory:.0f} MB")
    print(f"  Stage errors    {result['pipeline_stats']['stage_errors']}")
    print("=" * 62)
    print()
    print("  These figures describe this machine and this clip only. The bundled")
    print("  sample is synthetic; it is not representative of real footage.")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=REPO_ROOT / "datasets" / "sample" / "sample_drive.mp4",
    )
    parser.add_argument("--mode", choices=["real", "classical", "demo"], default="classical")
    parser.add_argument("--frames", type=int, default=200, help="frames to measure")
    parser.add_argument("--warmup", type=int, default=20, help="frames to discard first")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--frame-skip", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="directory for benchmark.json")
    args = parser.parse_args()

    if not args.video.exists():
        print(
            f"Video not found: {args.video}\n"
            "Generate the sample first: python scripts/make_sample_video.py",
            file=sys.stderr,
        )
        return 1

    result = run_benchmark(
        args.video,
        mode=InferenceMode(args.mode),
        frames=args.frames,
        warmup=args.warmup,
        width=args.width,
        height=args.height,
        frame_skip=args.frame_skip,
    )
    print_summary(result)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / "benchmark.json"
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"  Wrote {path}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
