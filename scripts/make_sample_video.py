#!/usr/bin/env python3
"""Generate the bundled synthetic sample video.

Renders a procedural road scene: a straight-to-curving carriageway with dashed
lane markings, moving vehicles, a pedestrian, a traffic light and a speed-limit
sign, under a simple perspective projection.

Why synthetic rather than a clip of real footage:

* **Licensing.** Real dashcam video carries copyright and often personal data
  (faces, plates). Generated geometry has neither, so the repository stays
  redistributable.
* **Determinism.** The same seed produces the same pixels, which makes it a
  usable fixture for E2E tests and for comparing two pipeline changes.
* **Honesty.** It contains real lane markings and real moving objects, so the
  classical backends genuinely have something to detect - but the README and
  ``datasets/configs/sample.yaml`` both state plainly that accuracy measured on
  it means nothing about real-world performance.

Usage::

    python scripts/make_sample_video.py
    python scripts/make_sample_video.py --seconds 20 --width 1280 --height 720
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUTPUT = REPO_ROOT / "datasets" / "sample" / "sample_drive.mp4"

# Scene colours (BGR).
SKY_TOP = (168, 122, 74)
SKY_BOTTOM = (214, 186, 150)
ROAD = (58, 58, 62)
ROAD_EDGE = (92, 92, 96)
GRASS = (72, 104, 68)
MARKING = (238, 238, 238)
CENTRE_MARKING = (60, 200, 235)


class SceneActor:
    """A vehicle or pedestrian travelling along the road."""

    def __init__(
        self,
        kind: str,
        lane_offset: float,
        depth: float,
        speed: float,
        colour: tuple[int, int, int],
        width_m: float,
        height_m: float,
    ) -> None:
        self.kind = kind
        self.lane_offset = lane_offset       # metres from road centre
        self.depth = depth                   # metres ahead of camera
        self.speed = speed                   # metres per frame (relative)
        self.colour = colour
        self.width_m = width_m
        self.height_m = height_m

    def advance(self, min_depth: float, max_depth: float) -> None:
        self.depth += self.speed
        if self.depth > max_depth:
            self.depth = min_depth
        elif self.depth < min_depth:
            self.depth = max_depth


class RoadRenderer:
    """Projects a simple flat-road world into an image."""

    def __init__(self, width: int, height: int, *, focal: float | None = None) -> None:
        self.width = width
        self.height = height
        self.horizon = height * 0.46
        # Focal length chosen for a ~60 degree horizontal field of view, which is
        # what the geometric depth estimator assumes when uncalibrated.
        self.focal = focal or (width / (2.0 * math.tan(math.radians(30.0))))
        self.camera_height = 1.5             # metres

    def project(self, lateral_m: float, depth_m: float, height_m: float = 0.0) -> tuple[int, int]:
        """Project a world point to image coordinates.

        World frame: x right, y up, z forward. Returns the pixel for a point at
        ``height_m`` above the road surface.
        """
        depth_m = max(depth_m, 0.5)
        x = self.width / 2.0 + self.focal * lateral_m / depth_m
        y = self.horizon + self.focal * (self.camera_height - height_m) / depth_m
        return round(x), round(y)

    def scale_at(self, depth_m: float) -> float:
        """Pixels per metre at a given depth."""
        return self.focal / max(depth_m, 0.5)


def draw_background(canvas: np.ndarray, renderer: RoadRenderer) -> None:
    """Sky gradient, ground plane and road surface."""
    _height, _width = canvas.shape[:2]
    horizon = int(renderer.horizon)

    # Vertical sky gradient.
    for y in range(horizon):
        t = y / max(horizon - 1, 1)
        colour = tuple(int(SKY_TOP[i] + (SKY_BOTTOM[i] - SKY_TOP[i]) * t) for i in range(3))
        canvas[y, :] = colour

    canvas[horizon:, :] = GRASS

    # Road as a filled polygon between the two edges, near and far.
    near, far = 6.0, 140.0
    half = 5.4  # half road width in metres (three ~3.6 m lanes)
    polygon = np.array([
        renderer.project(-half, near),
        renderer.project(-half, far),
        renderer.project(half, far),
        renderer.project(half, near),
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [polygon], ROAD)
    cv2.polylines(canvas, [polygon], True, ROAD_EDGE, 2, cv2.LINE_AA)


def draw_lane_markings(
    canvas: np.ndarray, renderer: RoadRenderer, phase: float, curvature: float
) -> None:
    """Solid edge lines plus dashed interior lane dividers."""
    near, far = 6.0, 130.0
    step = 1.2

    def lateral_with_curve(base: float, depth: float) -> float:
        # A gentle quadratic curve makes the polynomial fit meaningful rather
        # than trivially straight.
        return base + curvature * (depth ** 2) * 0.0016

    for base, dashed, colour in (
        (-5.4, False, MARKING),
        (-1.8, True, MARKING),
        (1.8, True, MARKING),
        (5.4, False, MARKING),
        (0.0, True, CENTRE_MARKING),
    ):
        depth = near
        while depth < far:
            if dashed:
                # 3 m painted, 6 m gap - close to real road markings, and the
                # phase makes them scroll toward the camera.
                cycle = (depth + phase) % 9.0
                if cycle > 3.0:
                    depth += step
                    continue
            start = renderer.project(lateral_with_curve(base, depth), depth)
            end = renderer.project(lateral_with_curve(base, depth + step), depth + step)
            thickness = max(1, int(renderer.scale_at(depth) * 0.14))
            cv2.line(canvas, start, end, colour, thickness, cv2.LINE_AA)
            depth += step


def draw_vehicle(canvas: np.ndarray, renderer: RoadRenderer, actor: SceneActor) -> None:
    """Draw a box-shaped vehicle with windows, lights and a shadow."""
    scale = renderer.scale_at(actor.depth)
    box_w = int(actor.width_m * scale)
    box_h = int(actor.height_m * scale)
    if box_w < 4 or box_h < 4:
        return

    cx, base_y = renderer.project(actor.lane_offset, actor.depth)
    x1, y1 = cx - box_w // 2, base_y - box_h
    x2, y2 = cx + box_w // 2, base_y

    if x2 < 0 or x1 > renderer.width or y2 < 0 or y1 > renderer.height:
        return

    # Contact shadow - gives the base a defined edge for the ground-plane
    # distance relation to key off.
    shadow = canvas.copy()
    cv2.ellipse(
        shadow, (cx, base_y), (max(2, box_w // 2), max(1, box_h // 10)),
        0, 0, 360, (20, 20, 22), -1,
    )
    cv2.addWeighted(shadow, 0.45, canvas, 0.55, 0, canvas)

    cv2.rectangle(canvas, (x1, y1), (x2, y2), actor.colour, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (24, 24, 26), max(1, box_h // 28))

    # Cabin/window band.
    if box_h > 14:
        wy1 = y1 + int(box_h * 0.16)
        wy2 = y1 + int(box_h * 0.52)
        cv2.rectangle(
            canvas,
            (x1 + int(box_w * 0.12), wy1),
            (x2 - int(box_w * 0.12), wy2),
            (48, 42, 38),
            -1,
        )

    # Rear lights.
    if box_h > 18:
        light_r = max(1, box_h // 14)
        ly = y2 - int(box_h * 0.24)
        cv2.circle(canvas, (x1 + int(box_w * 0.18), ly), light_r, (40, 40, 210), -1)
        cv2.circle(canvas, (x2 - int(box_w * 0.18), ly), light_r, (40, 40, 210), -1)


def draw_pedestrian(canvas: np.ndarray, renderer: RoadRenderer, actor: SceneActor, frame: int) -> None:
    """Draw a simple walking figure."""
    scale = renderer.scale_at(actor.depth)
    body_h = int(actor.height_m * scale)
    if body_h < 8:
        return

    cx, base_y = renderer.project(actor.lane_offset, actor.depth)
    body_w = max(2, int(body_h * 0.28))

    head_r = max(1, body_h // 8)
    head_y = base_y - body_h + head_r
    cv2.circle(canvas, (cx, head_y), head_r, (118, 142, 176), -1)

    cv2.rectangle(
        canvas,
        (cx - body_w // 2, head_y + head_r),
        (cx + body_w // 2, base_y - body_h // 3),
        (168, 92, 72),
        -1,
    )

    # Legs, with a walk cycle so motion segmentation has something to latch onto.
    swing = int(math.sin(frame * 0.35) * body_w * 0.45)
    cv2.line(canvas, (cx, base_y - body_h // 3), (cx - swing, base_y), (52, 52, 92),
             max(1, body_w // 3), cv2.LINE_AA)
    cv2.line(canvas, (cx, base_y - body_h // 3), (cx + swing, base_y), (52, 52, 92),
             max(1, body_w // 3), cv2.LINE_AA)


def draw_traffic_light(
    canvas: np.ndarray, renderer: RoadRenderer, depth: float, state: str
) -> None:
    """Draw a mast-mounted three-lamp traffic light."""
    scale = renderer.scale_at(depth)
    housing_h = int(0.9 * scale)
    housing_w = max(3, int(housing_h * 0.38))
    if housing_h < 12:
        return

    cx, ground_y = renderer.project(6.6, depth)
    top_y = ground_y - int(4.2 * scale)

    cv2.line(canvas, (cx, ground_y), (cx, top_y + housing_h), (58, 58, 62),
             max(1, housing_w // 3), cv2.LINE_AA)
    cv2.rectangle(canvas, (cx - housing_w // 2, top_y),
                  (cx + housing_w // 2, top_y + housing_h), (32, 32, 34), -1)

    lamp_r = max(1, housing_w // 3)
    lamps = {
        "red": (top_y + housing_h // 6, (36, 36, 226)),
        "yellow": (top_y + housing_h // 2, (40, 208, 226)),
        "green": (top_y + (5 * housing_h) // 6, (72, 200, 72)),
    }
    for name, (y, colour) in lamps.items():
        lit = name == state
        cv2.circle(canvas, (cx, y), lamp_r, colour if lit else (44, 44, 46), -1)
        if lit:
            # A soft halo makes the lit lamp dominant in HSV colour mass, which
            # is what the recogniser measures.
            glow = canvas.copy()
            cv2.circle(glow, (cx, y), lamp_r * 2, colour, -1)
            cv2.addWeighted(glow, 0.28, canvas, 0.72, 0, canvas)


def draw_speed_sign(canvas: np.ndarray, renderer: RoadRenderer, depth: float) -> None:
    """Draw a circular red-bordered speed-limit sign on a post."""
    scale = renderer.scale_at(depth)
    radius = int(0.35 * scale)
    if radius < 5:
        return

    cx, ground_y = renderer.project(-6.8, depth)
    centre_y = ground_y - int(2.4 * scale)

    cv2.line(canvas, (cx, ground_y), (cx, centre_y + radius), (128, 128, 132),
             max(1, radius // 4), cv2.LINE_AA)
    cv2.circle(canvas, (cx, centre_y), radius, (250, 250, 250), -1)
    cv2.circle(canvas, (cx, centre_y), radius, (42, 42, 214), max(2, radius // 4))

    if radius > 12:
        cv2.putText(
            canvas, "50", (cx - int(radius * 0.62), centre_y + int(radius * 0.34)),
            cv2.FONT_HERSHEY_SIMPLEX, radius / 26.0, (28, 28, 30),
            max(1, radius // 10), cv2.LINE_AA,
        )


def draw_watermark(canvas: np.ndarray) -> None:
    """Stamp the synthetic-source notice into the pixels themselves."""
    height, width = canvas.shape[:2]
    text = "SYNTHETIC SAMPLE - RESEARCH / SIMULATION ONLY"
    scale = width / 1400.0
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (8, height - text_h - 18), (18 + text_w, height - 6), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)
    cv2.putText(
        canvas, text, (13, height - 12), cv2.FONT_HERSHEY_SIMPLEX, scale,
        (215, 215, 215), 1, cv2.LINE_AA,
    )


def build_actors(rng: np.random.Generator) -> list[SceneActor]:
    """Construct the scripted cast. Speeds are relative to the ego vehicle."""
    return [
        # Lead vehicle, slowly closing - this is what drives the risk demo.
        SceneActor("car", 0.0, 34.0, -0.16, (128, 86, 52), 1.85, 1.50),
        # Overtaking car in the left lane, pulling away.
        SceneActor("car", -3.6, 22.0, 0.22, (58, 58, 168), 1.80, 1.45),
        # Truck in the right lane, roughly matched speed.
        SceneActor("truck", 3.6, 52.0, -0.05, (196, 186, 176), 2.45, 3.10),
        # Distant car, closing faster.
        SceneActor("car", 0.0, 92.0, -0.30, (72, 128, 92), 1.80, 1.48),
        # Pedestrian on the verge, stationary relative to the road.
        SceneActor("pedestrian", -7.4, 30.0, -0.18, (168, 92, 72), 0.55, 1.72),
    ]


def extract_frames(video: Path, directory: Path, *, stride: int = 10) -> int:
    """Write every Nth frame of ``video`` as a JPEG.

    The folder dataset adapter reads images, not video, so evaluation and the
    dataset endpoint need a still-image view of the same content. Extracting a
    strided subset rather than every frame keeps the directory small while still
    covering the whole clip.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for existing in directory.glob("frame_*.jpg"):
        existing.unlink()

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"could not reopen {video} to extract frames")

    written = 0
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if index % stride == 0:
                path = directory / f"frame_{written:04d}.jpg"
                cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                written += 1
            index += 1
    finally:
        capture.release()

    return written


def generate(
    output: Path,
    *,
    width: int = 640,
    height: int = 384,
    fps: int = 25,
    seconds: float = 12.0,
    seed: int = 7,
) -> Path:
    """Render the sample clip to ``output``."""
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    renderer = RoadRenderer(width, height)
    actors = build_actors(rng)
    total_frames = int(fps * seconds)

    # mp4v is the codec most reliably present in opencv-python-headless wheels.
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(
            f"could not open a video writer for {output}. "
            "The mp4v encoder may be unavailable in this OpenCV build."
        )

    try:
        for frame_index in range(total_frames):
            canvas = np.zeros((height, width, 3), dtype=np.uint8)

            # A slow curve that reverses partway through, so the lane fit has to
            # track real curvature rather than a constant.
            curvature = math.sin(frame_index / total_frames * math.pi * 1.4) * 1.1
            phase = (frame_index * 0.55) % 9.0

            draw_background(canvas, renderer)
            draw_lane_markings(canvas, renderer, phase, curvature)

            draw_speed_sign(canvas, renderer, depth=max(12.0, 70.0 - frame_index * 0.35))
            light_state = ("red", "green", "yellow")[(frame_index // (fps * 4)) % 3]
            draw_traffic_light(
                canvas, renderer, depth=max(14.0, 80.0 - frame_index * 0.30), state=light_state
            )

            # Painter's algorithm: far objects first so near ones occlude them.
            for actor in sorted(actors, key=lambda a: -a.depth):
                actor.advance(min_depth=8.0, max_depth=110.0)
                if actor.kind == "pedestrian":
                    draw_pedestrian(canvas, renderer, actor, frame_index)
                else:
                    draw_vehicle(canvas, renderer, actor)

            # Mild sensor noise so the frames are not unnaturally clean.
            noise = rng.normal(0, 2.2, canvas.shape).astype(np.int16)
            canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            draw_watermark(canvas)
            writer.write(canvas)
    finally:
        writer.release()

    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"video writer produced no output at {output}")

    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    parser.add_argument(
        "--no-frames", action="store_true", help="skip extracting still frames"
    )
    parser.add_argument("--frame-stride", type=int, default=10)
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        print(f"sample already exists: {args.output} (use --force to regenerate)")
        return 0

    path = generate(
        args.output,
        width=args.width,
        height=args.height,
        fps=args.fps,
        seconds=args.seconds,
        seed=args.seed,
    )
    size_mb = path.stat().st_size / 1e6
    print(
        f"wrote {path} ({size_mb:.2f} MB, {args.width}x{args.height}, "
        f"{args.fps} fps, {args.seconds:g}s)"
    )

    if not args.no_frames:
        frames_dir = path.parent / "frames"
        count = extract_frames(path, frames_dir, stride=args.frame_stride)
        print(f"wrote {count} still frames to {frames_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
