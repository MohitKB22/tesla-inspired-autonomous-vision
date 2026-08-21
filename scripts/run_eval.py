#!/usr/bin/env python3
"""Evaluate the pipeline against a public dataset.

Runs the configured pipeline over a dataset split and scores it with the metrics
in :mod:`evaluation`, then writes ``metrics.json`` and ``report.md``.

Metrics the selected dataset cannot support are recorded as ``null`` with a
reason. That is the whole point of the ``supports`` map on each adapter: KITTI has
no traffic-sign labels, CULane has no boxes, and reporting a fabricated zero for
either would be worse than reporting nothing.

Usage::

    python scripts/run_eval.py --dataset kitti --split val --limit 200 --out reports/
    python scripts/run_eval.py --dataset sample --limit 50 --out reports/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets import build_adapter, list_dataset_configs  # noqa: E402
from evaluation import (  # noqa: E402
    RunContext,
    build_report,
    evaluate_at_thresholds,
    evaluate_detections,
    evaluate_lanes,
    write_report,
)
from inference.config import PipelineConfig  # noqa: E402
from inference.pipeline import PerceptionPipeline  # noqa: E402
from ml.types import InferenceMode  # noqa: E402


def evaluate(
    dataset_name: str,
    split: str,
    limit: int | None,
    *,
    mode: InferenceMode,
    width: int,
    height: int,
    dataset_root: str | None,
) -> dict[str, Any]:
    """Run the pipeline over a dataset split and score the results."""
    adapter = build_adapter(dataset_name, dataset_root=dataset_root)
    info = adapter.info()

    if not info.available:
        raise SystemExit(
            f"Dataset '{dataset_name}' is not available.\n"
            f"  Expected root: {info.root}\n"
            f"  {info.setup_hint}\n"
            f"  License: {info.license}\n"
            f"  URL: {info.url}"
        )

    config = PipelineConfig(mode=mode, input_width=width, input_height=height)
    pipeline = PerceptionPipeline(config)
    backends = {i.stage: i.backend for i in pipeline.model_info()}

    print(f"Dataset : {dataset_name} ({split}) at {info.root}")
    print(f"Backends: {', '.join(f'{k}={v}' for k, v in backends.items())}")
    print(f"Supports: {', '.join(k for k, v in info.supports.items() if v) or 'nothing declared'}")
    print()

    predictions: list[list] = []
    truths: list[list] = []
    predicted_lanes: list[list] = []
    truth_lanes: list[list] = []
    latencies: list[float] = []
    image_height = height
    processed = 0
    started = time.perf_counter()

    for index, sample in enumerate(adapter.iter_samples(split, limit)):
        image = cv2.imread(str(sample.image_path))
        if image is None:
            print(f"  skipping undecodable image: {sample.image_path}")
            continue

        source_height, source_width = image.shape[:2]
        image_height = source_height

        event = pipeline.process_frame(image, index, index / 10.0)
        latencies.append(event.latency_ms)
        processed += 1

        if info.supports.get("detection") and sample.detections:
            # Ground truth from GTSRB marks a full-frame box with -1; resolve it
            # against the real image size now that it is known.
            resolved = []
            for detection in sample.detections:
                if detection.bbox.x2 < 0:
                    from ml.types import BBox

                    detection.bbox = BBox(0, 0, source_width, source_height)
                resolved.append(detection)
            predictions.append(event.objects)
            truths.append(resolved)

        if info.supports.get("lanes"):
            predicted_lanes.append([lane.points for lane in event.lanes.lanes])
            truth_lanes.append(sample.lanes)

        if processed % 25 == 0:
            print(f"  processed {processed} samples…")

    elapsed = time.perf_counter() - started
    pipeline.close()

    if processed == 0:
        raise SystemExit(f"No usable samples found in {dataset_name}/{split}.")

    detection_metrics = None
    if predictions:
        base = evaluate_detections(predictions, truths, iou_threshold=0.5)
        detection_metrics = base.to_dict()
        detection_metrics.update(
            {
                k: v
                for k, v in evaluate_at_thresholds(predictions, truths).items()
                if k.startswith("mAP")
            }
        )

    lane_metrics = None
    if predicted_lanes:
        lane_metrics = evaluate_lanes(predicted_lanes, truth_lanes, image_height).to_dict()

    ordered = sorted(latencies)
    performance = {
        "samples": processed,
        "wall_seconds": round(elapsed, 2),
        "fps": round(processed / elapsed, 2) if elapsed > 0 else 0.0,
        "mean_latency_ms": round(sum(ordered) / len(ordered), 2),
        "p95_latency_ms": round(ordered[int(0.95 * (len(ordered) - 1))], 2),
    }

    notes: list[str] = []
    if mode is InferenceMode.CLASSICAL:
        notes.append(
            "Classical backends were used. Scores are not comparable to published "
            "benchmarks, which use trained detectors."
        )
    if mode is InferenceMode.DEMO:
        notes.append(
            "**Demo mode produces synthetic detections unrelated to the images. "
            "These numbers are meaningless.**"
        )
    if not config.depth.is_calibrated:
        notes.append(
            "No camera calibration configured, so depth metrics (if any) are "
            "scale-aligned relative comparisons."
        )

    context = RunContext(
        dataset=dataset_name,
        split=split,
        mode=mode.value,
        device=config.device,
        samples=processed,
        backends=backends,
        calibrated=config.depth.is_calibrated,
        notes=notes,
    )

    return build_report(
        context,
        detection=detection_metrics,
        lanes=lane_metrics,
        tracking=None,   # needs a tracking-annotated sequence dataset
        depth=None,      # needs per-object depth ground truth
        performance=performance,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="sample", help=f"one of {list_dataset_configs()}")
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int, default=100, help="max samples (0 = all)")
    parser.add_argument("--mode", choices=["real", "classical", "demo"], default="classical")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports")
    parser.add_argument("--list", action="store_true", help="list configured datasets")
    args = parser.parse_args()

    if args.list:
        from datasets import available_datasets

        print("Configured datasets:\n")
        for entry in available_datasets(args.dataset_root):
            mark = "available" if entry["available"] else "NOT PRESENT"
            print(f"  {entry['name']:<12} {mark}")
            print(f"               root:     {entry['root']}")
            print(f"               license:  {entry['license']}")
            supported = ", ".join(k for k, v in entry["supports"].items() if v)
            print(f"               supports: {supported or 'nothing declared'}")
            if not entry["available"] and entry["setup_hint"]:
                print(f"               setup:    {entry['setup_hint']}")
            print()
        return 0

    report = evaluate(
        args.dataset,
        args.split,
        args.limit or None,
        mode=InferenceMode(args.mode),
        width=args.width,
        height=args.height,
        dataset_root=args.dataset_root,
    )

    json_path, markdown_path = write_report(report, args.out)
    print()
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")

    detection = report["metrics"]["detection"]
    if detection:
        print(
            f"\nDetection: precision {detection['precision']:.3f} "
            f"recall {detection['recall']:.3f} "
            f"F1 {detection['f1']:.3f} "
            f"mAP@0.5 {detection.get('mAP@0.5', 0):.3f}"
        )
    lanes = report["metrics"]["lanes"]
    if lanes:
        print(f"Lanes:     F1 {lanes['f1']:.3f} accuracy {lanes['accuracy']:.3f}")
    for stage, reason in report["unsupported"].items():
        print(f"Skipped {stage}: {reason}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
