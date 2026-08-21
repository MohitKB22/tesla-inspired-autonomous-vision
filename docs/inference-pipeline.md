# Inference Pipeline

> Research / Simulation Only — Not for Real-World Driving.

Stage-by-stage detail of `inference/pipeline.py`.

## Order and data flow

```
frame (source resolution)
  │
  ├─ preprocess ──────────► working frame + (scale_x, scale_y)
  │
  ├─ detect ──────────────► list[Detection]
  │
  ├─ lanes ───────────────► LaneResult
  │
  ├─ signs ───────────────► list[SignDetection]  ──┐
  │                                                 └─► annotates Detection.attributes
  ├─ depth ───────────────► list[DepthEstimate]   (aligned by index with detections)
  │
  ├─ track ───────────────► list[Track]
  │      └─ attach depth to tracks by IoU ──────────► Track.depth, Track.velocity_mps
  │
  ├─ risk ────────────────► (overall, per-track events)
  │
  └─ rescale to source ───► FrameEvent
```

## 1. Preprocessing

Resize to `AVP_INPUT_WIDTH` × `AVP_INPUT_HEIGHT`. Grayscale is converted to BGR;
BGRA has its alpha dropped.

A **plain resize, not a letterbox**. Letterboxing preserves aspect ratio but
introduces padding offsets that every downstream coordinate has to carry. A plain
resize makes the source↔working mapping a pure scale, which keeps the browser-side
overlay transform exact. The cost is a distorted aspect ratio during inference,
which the detectors tolerate.

## 2. Detection

See [model-selection.md](model-selection.md) for backend trade-offs. Every backend
routes through `BaseDetector.postprocess`, which applies, in order:

1. confidence gate (`AVP_CONF_THRESHOLD`)
2. class allowlist (`AVP_CLASS_FILTER`)
3. clip to frame bounds, dropping degenerate boxes
4. class-aware NMS (`AVP_IOU_THRESHOLD`)
5. containment-based duplicate merge
6. detection cap (`AVP_MAX_DETECTIONS`)

**Class-aware NMS** matters: a pedestrian standing in front of a car legitimately
overlaps it. Suppressing across classes would delete the pedestrian — the object
you least want to lose.

**Containment merging** catches what NMS misses. A small box nested inside a large
one has low IoU but is usually a duplicate of the same object.

## 3. Lane detection

```
frame
  ├─ threshold  ── HLS lightness (adaptive percentile)
  │                HLS yellow (hue 15-35, sat ≥ 80)
  │                Sobel-x ∧ Canny
  ├─ ROI mask   ── trapezoid over the road region
  ├─ warp       ── perspective transform to bird's-eye
  ├─ density gate ─ reject if > 28% of the mask is foreground
  ├─ histogram  ── seed left/right search from the lower half
  ├─ sliding windows ─ 10 windows, ±60px, recentre on ≥ 40 pixels
  ├─ polyfit    ── x = f(y), degree 2
  ├─ residual gate ─ reject if RMSE > 38% of the window margin
  ├─ plausibility ─ width, crossing, convergence checks
  ├─ smoothing  ── EMA over coefficients
  └─ unwarp     ── project sampled points back to image space
```

### Why fit `x = f(y)`

Lane markings are near-vertical in image space. Fitting `y = f(x)` is
ill-conditioned there — a tiny change in x spans a huge change in y. Fitting in
row space is stable.

### Why the bird's-eye warp

In warped space lane markings are near-vertical *and* roughly parallel, so a
sliding-window search is stable and a 2nd-order fit describes real curvature
rather than perspective distortion.

The warp trapezoid is symmetric about the frame centre in both source and
destination, which means the ego vehicle's forward axis maps exactly to
`warp_width / 2`. That is what makes the offset/width ratio meaningful for the
`ego_lane` estimate.

### The two rejection gates

Both were added after the detector confidently fitted lanes to pure random noise —
exactly the fabrication the platform is supposed to avoid.

- **Density gate.** Real lane markings are sparse; a warped mask that is >28%
  foreground means thresholding latched onto texture, noise or glare.
- **Residual gate.** A fit through points scattered across the whole ±60px search
  corridor is arithmetically valid and physically meaningless.

There is a regression test for this:
`tests/unit/test_lanes.py::test_degrades_rather_than_guessing_on_noise`.

## 4. Traffic signs and lights

The recogniser refines boxes the detector produced; it does not localise signs
itself.

**Light state** — HSV colour mass per lamp band (red wraps the hue circle, so it
needs two ranges). The winner must exceed the runner-up by
`light_dominance_ratio` (1.6×) and at least 2% of the box must be lit at all.
Otherwise: `unknown`.

**Sign type** — colour ratios plus `approxPolyDP` vertex count. Octagon + heavy
red is the one combination specific enough to name outright (`stop`). Everything
else resolves to a coarse family. **Sign contents are never read** without a
trained classifier, so `value` stays `null`.

## 5. Depth

Two pinhole relations, fused:

```
height relation:       Z = f · H / h        (H from class prior, h = box height)
ground-plane relation: Z = f · Hc / Δy      (Hc = camera height, Δy = base below horizon)
```

The ground-plane relation is weighted higher for nearby objects, where the base is
well resolved and the height relation is noisiest. It is skipped entirely for
truncated boxes and for infrastructure (lights and signs are mounted above the
road).

Without `AVP_CAMERA_FOCAL_PX` the focal length is inferred from an assumed 60°
horizontal field of view, `metric` is `false`, and `quality` is capped at 0.6.

MiDaS, when enabled, predicts relative inverse depth and is aligned per frame with
a least-squares fit of `1/distance ≈ a·disparity + b` against geometric estimates.
It inherits the geometric backend's calibration status.

## 6. Tracking

ByteTrack's core idea: do **not** discard low-confidence detections.

```
1. predict every track forward (Kalman, dt-scaled)
2. split detections: high (≥ 0.5) and low (0.15-0.5)
3. associate all tracks    ↔ high detections   (greedy IoU, class-gated)
4. associate leftover recent tracks ↔ low detections
5. spawn new tracks from unmatched HIGH detections only
6. retire tracks idle for > max_age_frames
```

Step 4 is what recovers occluded and distant objects, which is what stabilises the
temporal evidence the risk stage depends on.

Association is **class-gated**: a car cannot inherit a pedestrian's ID.

### Range rate

Computed by linear regression over the last 12 `(timestamp, distance)` pairs, not
a two-point difference. Monocular distance is noisy; a two-point estimate would
swing wildly frame to frame and make the risk stage flicker.

Rates above 55 m/s (~200 km/h closing) are discarded as depth artefacts rather
than trusted — feeding one to the risk stage would manufacture a false HIGH.

## 7. Risk

See [safety-and-limitations.md](safety-and-limitations.md) §3 for the full rule
set. Summary of the score:

```
base  = 0.55·urgency + 0.25·proximity + 0.20·lateral
score = clip(base × class_weight × (0.6 + 0.4·quality), 0, 1)
```

The **level** is then decided by rules, not by thresholding the score — because
"never HIGH on proximity alone" and "HIGH requires temporal evidence" are
categorical constraints that a continuous score cannot express.

## 8. Depth ↔ track association

Depth is computed per *detection*; risk reasons over *tracks*. The pipeline
matches them by best IoU with a class gate and a 0.2 floor.

This is correct because the tracker's reported box is the Kalman posterior, which
sits almost exactly on its matched detection. Tracks that coasted this frame (no
detection) keep their previous depth rather than being zeroed.

## 9. Rescaling

Everything is converted from working space back to source space:

- detection, sign and track boxes: scaled
- track velocities and trajectories: scaled
- lane points: scaled
- lane **coefficients: cleared** — a polynomial fitted in working space cannot be
  scaled, and leaving stale coefficients would be misleading. Rendering uses the
  points.

## Timing

`StageTiming` records per-stage milliseconds plus the total. FPS is a rolling
average over the last 30 completed frames — wall-clock, so it reflects real
throughput including I/O rather than just compute.

Measured on the bundled sample (640×384, classical, one CPU core):

| Stage | mean ms |
| --- | --- |
| detection | 13.3 |
| lanes | 3.7 |
| signs | 0.1 |
| depth | 0.1 |
| tracking | 0.4 |
| risk | 0.1 |
| **total** | **17.6** |

≈ 56 FPS, 2.26× the source frame rate. Reproduce with
`python scripts/benchmark.py --frames 120`.
