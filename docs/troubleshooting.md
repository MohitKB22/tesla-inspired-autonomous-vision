# Troubleshooting

> Research / Simulation Only — Not for Real-World Driving.

## First three things to check

```bash
curl -s localhost:8000/ready   | python -m json.tool   # what is broken
curl -s localhost:8000/api/models | python -m json.tool # which backends are live
curl -s localhost:8000/api/config | python -m json.tool # what config is actually loaded
```

`/ready` names the problem in its `issues` array. `/api/models` shows
`degraded_from` and `degraded_reason` when a backend was substituted. Most
questions are answered by one of these three.

---

## Startup

### `/ready` returns 503

A pipeline stage could not initialise. The `issues` array says which. Usually
`real` mode with `AVP_STRICT_MODELS=true` and no weights.

```bash
python scripts/download_models.py --detector yolov8n
# or
AVP_INFERENCE_MODE=classical make backend
```

### `/ready` says `degraded`

Not an error. A backend was substituted and the service still works. Check
`GET /api/models` → `degraded_reason`. Common cause: `real` mode without the ML
extras installed, falling back to `classical`.

### `ModuleNotFoundError: No module named 'ml'`

The repository root is not on `sys.path`. `app/main.py` inserts it automatically,
so this means you are running something else:

```bash
export PYTHONPATH="$PWD:$PWD/apps/backend"
# or
pip install -e .
```

### `error: package directory 'evaluation' does not exist`

`pip install -e .` from an incomplete checkout. Every package listed in
`pyproject.toml` must exist. Verify with `ls ml inference evaluation datasets`.

### `ImportError: libGL.so.1: cannot open shared object file`

A headless Linux box missing OpenCV's system libraries:

```bash
sudo apt-get install -y libgl1 libglib2.0-0
```

Also confirm you have `opencv-python-headless` (the declared dependency) and not
`opencv-python`, which pulls a full GUI stack.

---

## Inference

### No detections at all

Expected in some cases, and worth distinguishing:

1. **Classical backend on unsuitable footage.** It needs visible contrast between
   objects and the road surface. Night, fog and heavy rain produce very little.
2. **Threshold too high.** `AVP_CONF_THRESHOLD=0.25` and retry.
3. **Class filter set.** Check `/api/config` → `pipeline.detection.class_filter`.
4. **First frames.** The motion component needs ~12 frames of burn-in.

For real accuracy, install the extras and use YOLO — see
[model-selection.md](model-selection.md).

### Lane detection always degraded

Check `lanes.reason` in any frame event. It tells you which gate rejected the
frame:

| Reason | Meaning |
| --- | --- |
| `lane mask density … exceeds …` | thresholding latched onto texture or glare, not markings |
| `… residual … exceeds …` | support points are scattered, not on a line |
| `lane too narrow / too wide` | the warp trapezoid does not match this camera geometry |
| `boundaries are crossed` | left and right locked onto the same marking |
| `confidence … below floor` | genuine low confidence |

The most common real fix is the trapezoid. `LaneConfig.src_top_y`,
`src_top_left_x` and `src_top_right_x` assume a roughly centred, forward-facing
camera. A different mounting needs different values.

### Distances look wrong

They are estimates. Check `depth.metric`:

- **`false`** — no calibration. Values are relative, derived from an assumed 60°
  field of view. Set `AVP_CAMERA_FOCAL_PX`.
- **`true`** — calibrated, but still subject to class-height priors (±30%), the
  flat-road assumption, and super-linear growth with distance.

See [safety-and-limitations.md](safety-and-limitations.md) §3.

### Risk is always LOW

Usually correct. HIGH requires the object to be **inside the ego path**,
**closing**, and **confirmed over several frames**. Read `risk.reason` — it says
which condition was not met.

If `reason` mentions "input quality … below floor", depth or tracking confidence
is too low, and the platform declines to assert rather than guessing.

### Risk flickers between levels

Range rate is the noisy input. It is already smoothed by regression over 12
samples. If it still flickers, either the tracker is switching IDs (watch
`track_id` in consecutive frames) or depth quality is marginal. Raising
`AVP_RISK_MIN_TRACK_AGE` makes HIGH harder to reach.

### Track IDs keep changing

No re-identification embedding, so long full occlusions and same-class crossings
cause switches. Mitigations: raise `max_age_frames` so tracks coast longer; lower
`match_iou_threshold` for fast-moving objects; improve detection quality, which
helps more than any tracker parameter.

---

## Performance

### Low FPS

```bash
python scripts/benchmark.py --frames 200      # find the expensive stage
```

Typical fixes, in order of effect:

1. `AVP_FRAME_SKIP=1` — halves the load
2. Lower `AVP_INPUT_WIDTH`/`HEIGHT` to 480×288
3. `AVP_DEPTH_BACKEND=geometric` — MiDaS costs ~180 ms/frame on CPU
4. Disable lanes if you do not need them
5. `AVP_MAX_DETECTIONS=40`

### Memory grows during a long job

It should not — frames are streamed, and the event buffer is a bounded deque.
If it does, check `AVP_MAX_QUEUE_SIZE` and how many WebSocket clients are
attached; each holds its own queue.

### CUDA requested but not used

```bash
curl -s localhost:8000/api/models | grep device_resolved
```

If it says `cpu`, `torch.cuda.is_available()` returned False. Verify with
`python -c "import torch; print(torch.cuda.is_available())"`. The pipeline warns
and continues on CPU rather than crashing, which is why this can go unnoticed.

---

## Frontend

### Blank page

Check the browser console. Usually the backend is unreachable — the client says
so explicitly ("Cannot reach the backend. Is it running on port 8000?").

### Overlays misaligned with the video

The canvas transform accounts for `object-fit: contain` letterboxing and resizes
via `ResizeObserver`. Persistent misalignment almost always means a stale bundle:
hard-refresh (Ctrl/Cmd+Shift+R), or rebuild with `npm run build`.

### Video will not play

The browser must support the codec. The bundled sample is `mp4v`, which some
browsers reject. Re-encode to H.264:

```bash
ffmpeg -i datasets/sample/sample_drive.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4
```

### WebSocket closes immediately

The job id does not exist. Create the job first via `POST /api/inference/start`,
then connect to the `websocket_url` in the response.

### `dropped_events` appears

Your client could not keep up and older events were dropped from its queue. The
pipeline was unaffected. Increase `AVP_MAX_QUEUE_SIZE`, or reduce load with
`AVP_FRAME_SKIP`.

---

## Uploads

| Status | Cause | Fix |
| --- | --- | --- |
| 413 | exceeds `AVP_MAX_UPLOAD_MB` | raise it; also raise the proxy's limit |
| 415 | extension not allowed, or content/extension mismatch | check `AVP_ALLOWED_VIDEO_EXT` |
| 400 `empty_upload` | zero bytes | check the client |
| 400 `invalid_video` | OpenCV cannot decode it | re-encode to H.264 mp4 |
| 429 | `AVP_MAX_CONCURRENT_JOBS` reached | stop a job or raise the limit |

---

## Tests

### `RecursionError` during pytest teardown

A filesystem interaction, not a suite defect: `tmp_path` cleanup recurses on some
sandboxed and network filesystems.

```bash
pytest --basetemp=/tmp/avp-pytest
```

### Integration tests hang

Historically caused by a genuine deadlock — `VideoCapture.release()` called from
the event loop while `read()` was in flight in an executor thread. Fixed in
`inference/video.py` with an `RLock` and a `_released` flag. If you see a hang
after modifying frame sources, that is the first place to look.

---

## Still stuck

Collect this before reporting:

```bash
curl -s localhost:8000/api/config > config.json
curl -s localhost:8000/api/models > models.json
curl -s localhost:8000/ready > ready.json
python scripts/benchmark.py --frames 50 --out reports/
```

Include the `request_id` from the failing response — it links to every log line
for that request.
