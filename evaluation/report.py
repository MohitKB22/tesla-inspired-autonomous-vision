"""Evaluation report generation.

Emits two artefacts from one result set:

* ``metrics.json`` - machine-readable, for CI gates and regression tracking.
* ``report.md`` - human-readable, with the caveats attached to the numbers they
  qualify rather than buried in a footnote.

The report deliberately leads with the run's configuration (backend, mode,
calibration state, dataset). A detection score means nothing without knowing
whether it came from YOLO or from the classical fallback, and separating the two
is how misleading comparisons happen.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DISCLAIMER = "Research / Simulation Only - Not for Real-World Driving"


@dataclass
class RunContext:
    """Everything needed to interpret a set of metrics."""

    dataset: str
    split: str
    mode: str
    device: str
    samples: int
    backends: dict[str, str] = field(default_factory=dict)
    calibrated: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "split": self.split,
            "mode": self.mode,
            "device": self.device,
            "samples": self.samples,
            "backends": self.backends,
            "calibrated": self.calibrated,
            "notes": self.notes,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        }


def build_report(
    context: RunContext,
    *,
    detection: dict[str, Any] | None = None,
    lanes: dict[str, Any] | None = None,
    tracking: dict[str, Any] | None = None,
    depth: dict[str, Any] | None = None,
    performance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the machine-readable result document.

    Sections the dataset cannot support are recorded as ``null`` with a stated
    reason. They are never estimated or omitted silently - an absent metric and
    a zero metric mean very different things.
    """
    unsupported: dict[str, str] = {}
    if detection is None:
        unsupported["detection"] = f"{context.dataset} provides no 2D detection labels"
    if lanes is None:
        unsupported["lanes"] = f"{context.dataset} provides no lane annotations"
    if tracking is None:
        unsupported["tracking"] = f"{context.dataset} provides no track identities"
    if depth is None:
        unsupported["depth"] = f"{context.dataset} provides no depth ground truth"

    return {
        "disclaimer": DISCLAIMER,
        "context": context.to_dict(),
        "metrics": {
            "detection": detection,
            "lanes": lanes,
            "tracking": tracking,
            "depth": depth,
            "performance": performance,
        },
        "unsupported": unsupported,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render the human-readable report."""
    context = report["context"]
    metrics = report["metrics"]
    lines: list[str] = []

    lines.append("# Evaluation Report")
    lines.append("")
    lines.append(f"> **{DISCLAIMER}**")
    lines.append("")
    lines.append(
        "> Metrics below describe this repository's perception pipeline on the "
        "stated dataset only. They are not a safety claim and do not imply "
        "fitness for any real-world driving use."
    )
    lines.append("")

    # --- Run configuration comes first, on purpose.
    lines.append("## Run configuration")
    lines.append("")
    lines.append("| Setting | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Dataset | `{context['dataset']}` (split `{context['split']}`) |")
    lines.append(f"| Samples evaluated | {context['samples']} |")
    lines.append(f"| Inference mode | `{context['mode']}` |")
    lines.append(f"| Device | `{context['device']}` |")
    lines.append(
        f"| Camera calibration | {'configured' if context['calibrated'] else '**none** - depth is relative'} |"
    )
    for stage, backend in sorted(context.get("backends", {}).items()):
        lines.append(f"| Backend: {stage} | `{backend}` |")
    lines.append(f"| Generated | {context['generated_at']} |")
    lines.append("")

    if context["mode"] == "demo":
        lines.append(
            "> **These numbers are meaningless.** The run used `demo` mode, whose "
            "detections are synthetic and unrelated to the input pixels."
        )
        lines.append("")
    elif context["mode"] == "classical":
        lines.append(
            "> Run used the **classical** (OpenCV) backends, not a trained "
            "detector. Expect substantially lower scores than published "
            "benchmarks, which use learned models."
        )
        lines.append("")

    for note in context.get("notes", []):
        lines.append(f"- {note}")
    if context.get("notes"):
        lines.append("")

    # --- Detection
    lines.append("## Detection")
    lines.append("")
    detection = metrics.get("detection")
    if not detection:
        lines.append(
            f"_Not evaluated: {report['unsupported'].get('detection', 'no data')}._"
        )
    else:
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        for key in ("precision", "recall", "f1", "mean_iou"):
            if key in detection:
                lines.append(f"| {key.replace('_', ' ').title()} | {detection[key]:.4f} |")
        for key in detection:
            if key.startswith("mAP"):
                lines.append(f"| {key} | {detection[key]:.4f} |")
        lines.append("")

        per_class = detection.get("per_class") or {}
        if per_class:
            lines.append("### Per class")
            lines.append("")
            lines.append("| Class | Support | Precision | Recall | F1 | AP | Mean IoU |")
            lines.append("| --- | --: | --: | --: | --: | --: | --: |")
            for name, entry in sorted(per_class.items()):
                lines.append(
                    f"| {name} | {entry['support']} | {entry['precision']:.3f} | "
                    f"{entry['recall']:.3f} | {entry['f1']:.3f} | "
                    f"{entry['average_precision']:.3f} | {entry['mean_iou']:.3f} |"
                )
            lines.append("")
            zero_support = [n for n, e in per_class.items() if e["support"] == 0]
            if zero_support:
                lines.append(
                    f"_Classes absent from this dataset's labels and excluded from "
                    f"the averages: {', '.join(sorted(zero_support))}._"
                )
                lines.append("")
    lines.append("")

    # --- Lanes
    lines.append("## Lane detection")
    lines.append("")
    lanes = metrics.get("lanes")
    if not lanes:
        lines.append(f"_Not evaluated: {report['unsupported'].get('lanes', 'no data')}._")
    else:
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        for key in ("precision", "recall", "f1", "accuracy", "prediction_rate"):
            if key in lanes:
                lines.append(f"| {key.replace('_', ' ').title()} | {lanes[key]:.4f} |")
        lines.append(f"| Correct abstentions | {lanes.get('correct_abstentions', 0)} |")
        lines.append(f"| Hallucinated lanes | {lanes.get('hallucinations', 0)} |")
        lines.append("")
        lines.append(
            "_`prediction_rate` is the share of frames where the detector was "
            "confident enough to emit geometry. A low rate with high precision "
            "means the detector is correctly declining rather than guessing._"
        )
    lines.append("")

    # --- Tracking
    lines.append("## Tracking")
    lines.append("")
    tracking = metrics.get("tracking")
    if not tracking:
        lines.append(f"_Not evaluated: {report['unsupported'].get('tracking', 'no data')}._")
    else:
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        for key in ("MOTA", "MOTP", "IDF1", "precision", "recall"):
            if key in tracking:
                lines.append(f"| {key} | {tracking[key]:.4f} |")
        lines.append(f"| Identity switches | {tracking.get('identity_switches', 0)} |")
        lines.append("")
        lines.append(
            "_MOTA is dominated by detection quality, IDF1 by association "
            "quality. MOTA can be negative when false positives exceed the "
            "ground-truth count._"
        )
    lines.append("")

    # --- Depth
    lines.append("## Depth")
    lines.append("")
    depth = metrics.get("depth")
    if not depth:
        lines.append(f"_Not evaluated: {report['unsupported'].get('depth', 'no data')}._")
    else:
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        for key in ("abs_rel", "sq_rel", "rmse_m", "rmse_log",
                    "delta_1.25", "delta_1.25^2", "delta_1.25^3"):
            if key in depth:
                lines.append(f"| {key} | {depth[key]:.4f} |")
        lines.append("")
        lines.append(f"_{depth.get('interpretation', '')}_")
    lines.append("")

    # --- Performance
    lines.append("## Performance")
    lines.append("")
    performance = metrics.get("performance")
    if not performance:
        lines.append("_Not measured._")
    else:
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        for key, value in performance.items():
            formatted = f"{value:.2f}" if isinstance(value, float) else str(value)
            lines.append(f"| {key.replace('_', ' ').title()} | {formatted} |")
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(
        "Generated by `scripts/run_eval.py`. Reproduce with the command recorded "
        "in `metrics.json` under `context`."
    )
    lines.append("")

    return "\n".join(lines)


def write_report(report: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    """Write ``metrics.json`` and ``report.md``, returning both paths."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    json_path = directory / "metrics.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=False)
        handle.write("\n")

    markdown_path = directory / "report.md"
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    return json_path, markdown_path
