# Architecture

> Research / Simulation Only — Not for Real-World Driving.

## Layering

The repository is four layers, each depending only on the ones below it.

```
┌──────────────────────────────────────────────────────────┐
│  apps/frontend        React dashboard (browser)          │
├──────────────────────────────────────────────────────────┤
│  apps/backend         FastAPI: HTTP, WebSocket, uploads  │
├──────────────────────────────────────────────────────────┤
│  inference            pipeline, frame sources, jobs      │
├──────────────────────────────────────────────────────────┤
│  ml                   detection, lanes, signs, depth,    │
│                       tracking, risk  (numpy + opencv)   │
└──────────────────────────────────────────────────────────┘
      datasets/         adapters + configs (no data)
      evaluation/       metrics + reports
```

**`ml` never imports the web framework, reads the environment, or touches disk
paths.** It receives explicit configuration objects and returns dataclasses. That
is what makes it unit-testable without a server and reusable outside this
repository.

`inference` owns everything about *running* perception: resolution handling,
timing, stage isolation, job lifecycle, streaming, back-pressure.

`apps/backend` owns only HTTP concerns: validation, serialisation, auth-shaped
middleware, error mapping.

## Request flow

```
Browser                Backend                    Pipeline           Source
   │                      │                          │                 │
   │ POST /inference/start│                          │                 │
   ├─────────────────────>│                          │                 │
   │                      │ open_source() + probe    │                 │
   │                      ├──────────────────────────┼────────────────>│
   │                      │<─────── SourceInfo ──────┼─────────────────┤
   │<──── job_id ─────────┤                          │                 │
   │                      │                          │                 │
   │ WS /ws/inference/{id}│                          │                 │
   ├─────────────────────>│                          │                 │
   │<─── {connected} ─────┤                          │                 │
   │                      │   ┌── worker task ──┐    │                 │
   │                      │   │ read frame      ├────┼────────────────>│
   │                      │   │ process_frame   ├───>│                 │
   │                      │   │ broadcast       │    │                 │
   │<─── {frame} × N ─────┤   └─────────────────┘    │                 │
   │<─── {complete} ──────┤                          │                 │
```

## Threading model

OpenCV decoding and NumPy inference are blocking and release the GIL only
partially. Both run in a thread executor; the event loop stays free to serve
HTTP and WebSocket traffic.

```
 event loop thread            executor threads
 ─────────────────            ────────────────
 HTTP handlers                frame decode  (cv2.VideoCapture.read)
 WebSocket writes             pipeline.process_frame
 job bookkeeping              pipeline.warmup
 subscriber fan-out           source.release
```

**The capture object is touched from both.** `VideoFileSource` therefore holds an
`RLock` around every capture operation and a `_released` flag the generator
checks each iteration. Without it, a `release()` from the event loop during an
in-flight `read()` deadlocks inside OpenCV — a bug this repository hit and fixed;
see the note in `inference/video.py`.

## Back-pressure

Each WebSocket subscriber owns a bounded queue (`AVP_MAX_QUEUE_SIZE`, default 32).
When it fills, the **oldest** event is dropped and a counter increments, surfaced
to the client as `dropped_events`.

This is the right trade-off for a live view: a stale frame is worthless, and
unbounded buffering is an out-of-memory error waiting for a long clip. The
pipeline is never stalled by a slow client.

## Stage isolation

Every stage after detection runs inside `PerceptionPipeline._safe`. A stage that
throws degrades *that stage for that frame* and increments `stage_errors`; it does
not kill the job. Detection is the exception — without it the frame has no
content, so the error propagates.

This matters in practice: a malformed frame that breaks the lane warp should cost
you lane geometry for one frame, not the remaining nine minutes of the clip.

## Coordinate spaces

Three spaces exist, and confusing them is the classic source of misaligned
overlays.

| Space | Where | Notes |
| --- | --- | --- |
| Source | the input video's own resolution | everything the API emits |
| Working | `AVP_INPUT_WIDTH` × `AVP_INPUT_HEIGHT` | where inference runs |
| Bird's-eye | `warp_width` × `warp_height` | lane fitting only |

The pipeline rescales detections, tracks, signs and lane points back to **source**
space before emitting them, so the frontend can overlay them on the original video
without knowing anything about pipeline internals.

A plain resize is used rather than a letterbox, deliberately: it keeps the mapping
a pure scale, which makes the browser-side transform exact and trivial.

Lane *coefficients* are cleared during rescaling — a polynomial fitted in working
space cannot simply be scaled — while the sampled `points` are converted and
remain correct. Rendering uses the points.

## Pluggable backends

Every stage is an ABC in `ml/base.py` with two or more implementations, selected
by a `build_*` factory that implements the fallback policy in one place:

| Stage | Backends |
| --- | --- |
| detection | `yolo` (optional) · `classical` · `demo` |
| lanes | `classical` |
| traffic_signs | colour/shape · optional classifier head |
| depth | `midas` (optional) · `geometric` · `none` |
| tracking | ByteTrack-style |
| risk | heuristic |

Adding a learned lane model means implementing `LaneDetector` and registering it
in `build_lane_detector`. Nothing downstream changes.

## Why these choices

**Why is the core dependency-light?** `numpy` + `opencv-python-headless` only.
Torch is ~2 GB installed; requiring it to see the dashboard would make the first
run a coffee break. The optional-extras split means `make install && make dev`
works in under a minute on a clean machine.

**Why greedy matching instead of Hungarian?** For IoU-gated single-frame
association the two agree in the overwhelming majority of cases, and greedy avoids
a SciPy dependency while staying deterministic — which matters for reproducible
tests.

**Why is the Kalman filter hand-written?** It is 60 lines of linear algebra.
FilterPy or SciPy would be a heavy dependency for that, on a platform whose whole
premise is installing cleanly on a bare CPU box.

**Why is risk a heuristic rather than a model?** Because the deliverable is an
*explainable* risk state. A learned model would score better on a benchmark and
be useless for the thing this platform is for: showing why the system reached a
conclusion.

## Related documents

- [inference-pipeline.md](inference-pipeline.md) — stage-by-stage detail
- [model-selection.md](model-selection.md) — backend trade-offs
- [api.md](api.md) — endpoint reference
- [safety-and-limitations.md](safety-and-limitations.md) — what not to trust
