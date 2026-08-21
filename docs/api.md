# API Reference

> Research / Simulation Only — Not for Real-World Driving.

Interactive documentation is generated at `/docs` (Swagger) and `/redoc`. This
page covers the parts a schema cannot express: what the fields *mean*, and how to
read them honestly.

Base URL in development: `http://localhost:8000`

## Conventions

**Errors** are always a JSON object with the same shape:

```json
{
  "error": "path_traversal",
  "message": "path escapes its allowed directory: ../../etc/passwd",
  "status_code": 400,
  "request_id": "3f9a1c2e8b7d4a10",
  "details": null
}
```

`request_id` also appears in the `X-Request-ID` response header and in every log
line for that request. Quote it when reporting a problem.

**Unknown is not zero.** Any field that can legitimately be unknown is `null`,
never a placeholder. `distance_m: null` means "could not be estimated";
`distance_m: 0` would mean "at the camera".

---

## System

### `GET /health`

Liveness. Always 200 while the process is running; does not touch models.

### `GET /ready`

Readiness. Returns **503** when a pipeline stage is unavailable, so an
orchestrator will not route traffic to an instance that cannot run inference.

```json
{
  "status": "degraded",
  "mode": "classical",
  "device": "cpu",
  "stages_ready": 6,
  "stages_total": 6,
  "issues": ["detection: running 'classical' instead of 'real' (weights not found)"],
  "active_jobs": 1
}
```

`degraded` returns **200**: the service works, but a backend was substituted.
Check `/api/models` for the detail.

### `GET /metrics`

Prometheus text exposition. Counters, gauges and a latency histogram. Metrics are
process-local — scrape each worker.

### `GET /api/config`

Effective runtime configuration with secrets redacted. Useful for confirming
which profile is actually live.

---

## Models

### `GET /api/models`

One entry per pipeline stage.

```json
{
  "mode": "classical",
  "device_requested": "cuda",
  "device_resolved": "cpu",
  "all_available": true,
  "models": [
    {
      "stage": "detection",
      "backend": "classical",
      "status": "ready",
      "degraded_from": "real",
      "degraded_reason": "[detection] ultralytics/torch not installed",
      "limitations": ["Substantially lower accuracy than a trained detector.", "..."]
    }
  ]
}
```

Three fields are worth reading every time:

- **`device_resolved`** — what is actually in use. It differs from
  `device_requested` when CUDA was asked for but unavailable.
- **`degraded_from`** — set when a requested backend could not load and a
  fallback is running. A degraded run is never silent.
- **`limitations`** — the backend's own honest statement of what it cannot do.

---

## Datasets

### `GET /api/datasets`

Configured datasets and whether their files are present on this machine. No
dataset is bundled or downloaded automatically.

```json
{
  "dataset_root": "/data/driving",
  "datasets": [
    {
      "name": "kitti",
      "available": false,
      "license": "CC BY-NC-SA 3.0 (non-commercial)",
      "url": "https://www.cvlibs.net/datasets/kitti/",
      "supports": {"detection": true, "lanes": false, "depth": true},
      "setup_hint": "Download kitti from ... and set its path in datasets/configs/kitti.yaml"
    }
  ],
  "samples": ["sample_drive.mp4"]
}
```

`supports` drives evaluation: metrics a dataset cannot support are reported as
`null` with a reason rather than estimated.

---

## Inference

### `POST /api/inference/image`

Single-frame, synchronous, stateless.

```bash
curl -X POST http://localhost:8000/api/inference/image -F file=@frame.jpg
```

Returns a full `FrameEvent`. Note that one frame provides **no temporal
evidence**, so risk will typically be `LOW` or `UNKNOWN` with a reason saying
exactly that — this is correct behaviour, not a failure.

Rejects: non-image extensions (415), oversized payloads (413), undecodable bytes
(400), and video content disguised with an image extension (415).

### `POST /api/inference/video`

Upload and (optionally) start processing.

```bash
curl -X POST "http://localhost:8000/api/inference/video?autostart=true&max_frames=300" \
     -F file=@drive.mp4
```

The upload is streamed to disk with the size limit enforced **mid-stream**, so an
oversized file is cut off early rather than after consuming the disk. Filenames
are sanitised and prefixed with a random id; the name you send is never used
directly on the filesystem.

### `POST /api/inference/start`

Start a job from a source identifier.

```json
{ "source": "sample:sample_drive.mp4", "max_frames": 300, "fps": 10.0 }
```

Source schemes:

| Scheme | Root | Example |
| --- | --- | --- |
| `sample:` | `AVP_SAMPLE_DIR` | `sample:sample_drive.mp4` |
| `upload:` | `AVP_UPLOAD_DIR` | `upload:a1b2c3_clip.mp4` |
| `dataset:` | `AVP_DATASET_ROOT` | `dataset:kitti/training/image_2/000000.png` |

Every path is resolved and verified to stay inside its root, symlinks included.
Traversal attempts return 400 `path_traversal`.

Returns 429 when `AVP_MAX_CONCURRENT_JOBS` is reached.

### `POST /api/inference/stop`

```json
{ "job_id": "e9f1ad94cfd84c1f" }
```

Requests cancellation and waits briefly. The worker may be inside a blocking
decode, which cancellation cannot interrupt; the job winds down on its own and
the response returns without blocking the API.

### `GET /api/inference/{job_id}` · `GET /api/inference/jobs`

Job status, and a list of known jobs newest-first.

### `GET /api/results/{job_id}?limit=200`

Aggregated results: the summary, a bounded window of recent frame events, and the
full MEDIUM/HIGH risk timeline.

Event history is capped in memory (600 frames), so `events_available` can be lower
than `frames_processed` for a long run. The risk timeline is retained separately
and more generously, because that is what people come back for.

### `GET /api/media/{scheme}/{filename}`

Serves sample and upload media for `<video>` playback. Only `sample` and `upload`
are reachable.

---

## WebSocket

### `WS /ws/inference/{job_id}`

**Server → client**

```jsonc
// once, on connect
{"type": "connected", "job_id": "...", "mode": "classical", "demo": false,
 "source": {...}, "disclaimer": "Research / Simulation Only - Not for Real-World Driving"}

// per processed frame
{"type": "frame", "data": { /* FrameEvent */ }}

// once, before close
{"type": "complete", "status": "completed", "frames_sent": 300, "summary": {...}}

// on error; the socket stays open for recoverable cases
{"type": "error", "error": "job_not_found", "message": "..."}
```

**Client → server**

```jsonc
{"action": "ping"}     // → {"type": "pong"}
{"action": "status"}   // → {"type": "status", "data": {...}}
{"action": "stop"}     // → {"type": "stopping", "job_id": "..."}
```

An unknown action or malformed JSON produces an `error` message **without closing
the socket** — a buggy client cannot take down its own stream.

Send a ping every ~20 s. Proxies commonly drop idle WebSocket connections after
60 s, and a long clip with sparse output would otherwise be cut off.

### `dropped_events`

If this appears on a frame payload, your client could not keep up and older
events were dropped from its queue. The pipeline was unaffected; only your view
skipped frames.

---

## The FrameEvent payload

```jsonc
{
  "frame_id": 1842,
  "timestamp": 73.68,          // seconds into the source
  "fps": 56.5,                 // pipeline throughput, not source frame rate
  "latency_ms": 17.6,
  "width": 1280, "height": 720, // SOURCE resolution; all geometry is in this space

  "objects": [{
    "bbox": [412.5, 233.1, 588.0, 361.7],   // x1, y1, x2, y2
    "confidence": 0.87,
    "class_name": "car",
    "attributes": {"source": "road-contrast", "light_state": "red"}
  }],

  "lanes": {
    "lanes": [{"side": "left", "points": [[x, y], ...], "confidence": 0.86}],
    "lane_confidence": 0.86,
    "ego_lane": "center",       // position WITHIN the lane, not which lane
    "degraded": false,
    "reason": ""                // populated whenever degraded is true
  },

  "tracks": [{
    "track_id": 7,
    "confirmed": true,          // false = tentative, below the hit threshold
    "depth": {
      "distance_m": 18.4,
      "metric": false,          // ← FALSE means this is an ESTIMATE, not a measurement
      "quality": 0.62,
      "method": "geometric-fused-uncalibrated"
    },
    "velocity_mps": -4.2        // negative = closing; null when not estimable
  }],

  "risk": {
    "level": "MEDIUM",
    "risk": "MEDIUM",           // alias, kept for spec compatibility
    "score": 0.48,
    "ttc_seconds": 4.4,         // null unless mathematically valid
    "reason": "car #7 in ego path at 18.4 m, closing at 4.2 m/s",
    "quality": 0.62,
    "factors": {"proximity": 0.11, "lateral": 0.83, "urgency": 0.0}
  },

  "mode": "classical",
  "demo": false                 // true ⇒ SYNTHETIC data, watermarked in the UI
}
```

### Reading it honestly

| Field | What it actually means |
| --- | --- |
| `depth.metric: false` | Uncalibrated. Display as "Estimated distance". Useful for ordering, not measuring. |
| `distance_m: null` | Could not be estimated. Not zero. |
| `ttc_seconds: null` | Not mathematically valid — the object is not closing, or depth quality is too poor. |
| `lanes.degraded: true` | Geometry suppressed. `reason` says why. |
| `ego_lane: "unknown"` | Genuinely unknown, not "centred". |
| `demo: true` | Synthetic. Unrelated to the input pixels. |
| `risk.reason` | Always populated. If a level ever appears without one, that is a bug. |

## Status codes

| Code | When |
| --- | --- |
| 200 / 201 | success |
| 400 | undecodable input, invalid source, path traversal |
| 404 | unknown job, missing source or media |
| 413 | upload exceeds `AVP_MAX_UPLOAD_MB` |
| 415 | unsupported extension, or content/extension mismatch |
| 422 | request validation failed; `details.errors` lists the fields |
| 429 | `AVP_MAX_CONCURRENT_JOBS` reached |
| 500 | internal error; quote the `request_id` |
| 503 | `/ready` only — a stage is unavailable |
