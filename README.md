# Autonomous Vision Platform

> ## RESEARCH / SIMULATION ONLY - NOT FOR REAL-WORLD DRIVING
>
> This is a **perception research and simulation platform**. It analyses prerecorded
> video and images. It does **not** control a vehicle, steering, throttle, brakes, or
> any physical system, and it contains no vehicle-control code. Nothing here is a
> certified autonomous-driving capability, an ADAS product, or a safety system.
> Outputs (distance, risk, lane geometry) are **estimates from an uncalibrated
> monocular pipeline** and must never be relied on for safety decisions.

An end-to-end computer-vision command center: object detection, lane detection,
traffic sign/light recognition, monocular depth estimation, multi-object tracking,
and transparent collision-risk estimation - streamed live to a React dashboard
over WebSocket.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Safety disclaimer](#2-safety-disclaimer)
3. [Architecture](#3-architecture)
4. [Features](#4-features)
5. [Tech stack](#5-tech-stack)
6. [Folder structure](#6-folder-structure)
7. [Installation](#7-installation)
8. [Dataset setup](#8-dataset-setup)
9. [Model setup](#9-model-setup)
10. [CPU usage](#10-cpu-usage)
11. [GPU usage](#11-gpu-usage)
12. [Running locally](#12-running-locally)
13. [Docker usage](#13-docker-usage)
14. [API reference](#14-api-reference)
15. [Evaluation](#15-evaluation)
16. [Troubleshooting](#16-troubleshooting)
17. [Known limitations](#17-known-limitations)
18. [Future improvements](#18-future-improvements)

---

## 1. Project overview

The platform accepts a prerecorded road video, an image sequence, or a sample from a
public driving dataset, and runs a staged perception pipeline over it. Every stage is
a pluggable backend behind a stable interface, so the system runs on a bare CPU box
with classical computer vision and transparently upgrades to neural backends when
model weights are present.

Three execution modes, never mixed:

| Mode | Backends | How results are labelled |
| --- | --- | --- |
| `real` | YOLO detector + MiDaS depth (requires weights) | real results |
| `classical` | OpenCV road-contrast/motion/HOG detection, Hough+polyfit lanes, geometric depth | real results, lower accuracy |
| `demo` | deterministic synthetic detections | **DEMO** watermark in the UI and `demo: true` in every payload |

`real` mode never falls back silently. If weights are missing it either raises a clear
setup error (`AVP_STRICT_MODELS=true`) or degrades to `classical` and reports that
through `GET /api/models` (`degraded_from`, `degraded_reason`) and in the dashboard.

## 2. Safety disclaimer

Full detail: [docs/safety-and-limitations.md](docs/safety-and-limitations.md). Summary:

- No vehicle control of any kind exists in this repository.
- Distances are **estimated**, not measured. Without camera calibration they are
  relative, `metric: false`, and labelled "Estimated distance" in the UI.
- Risk levels come from a documented, inspectable heuristic - not a certified
  safety model, and not validated against ISO 26262, ISO 21448/SOTIF or UNECE.
- Every risk output carries a human-readable `reason` and a `quality` score.
- `HIGH` risk requires the object to be inside the predicted ego path, closing,
  and confirmed over several frames. **Proximity alone never produces HIGH.**

## 3. Architecture

```
Video / Image
     |
     v
Frame Decoder (bounded queue, no full-video RAM load)
     v
Preprocessing (resize to working resolution)
     v
Object Detection -----------+
     v                      |
Lane Detection              |
     v                      |
Traffic Sign / Light        |
     v                      |
Depth Estimation            |
     v                      |
Object Tracking ------------+
     v                      |
Temporal State -------------+
     v
Risk Estimation
     v
Event Aggregation
     v
REST + WebSocket (FastAPI)
     v
React Dashboard
```

See [docs/architecture.md](docs/architecture.md) and
[docs/inference-pipeline.md](docs/inference-pipeline.md).

## 4. Features

- **Detection** - car, truck, bus, motorcycle, bicycle, pedestrian, traffic light,
  traffic sign. Configurable confidence/IoU thresholds, class filtering, class-aware
  NMS, containment-based duplicate merging.
- **Lanes** - perspective-warped edge extraction, sliding-window lane-point search,
  2nd-order polynomial fit, plausibility gate, lane centre, ego-lane estimate,
  per-frame confidence. Returns `unknown` rather than fabricating geometry.
- **Traffic signs / lights** - HSV colour-mass lamp-state classification and
  colour+shape sign typing, with an optional GTSRB classifier head. Emits `unknown`
  instead of guessing.
- **Depth** - geometric pinhole estimation from bounding-box height and a
  ground-plane relation, optionally refined by MiDaS with per-frame scale alignment.
  Temporally smoothed, always accompanied by `quality` and a `metric` flag.
- **Tracking** - ByteTrack-style two-stage association with a constant-velocity
  Kalman filter. Handles occlusion, temporary disappearance, duplicate detections,
  frame drops; association is class-gated.
- **Risk** - transparent scoring over distance, lateral offset from the ego path,
  range rate, TTC (only when mathematically valid), class, and temporal persistence.
- **Dashboard** - dark automotive theme, canvas overlays, per-layer toggles,
  playback controls, live metrics strip, event/track timeline.
- **Ops** - JSON structured logs with request IDs, Prometheus `/metrics`, health and
  readiness probes, Docker Compose (CPU + GPU profiles), GitHub Actions CI.

## 5. Tech stack

**Frontend** - React 18, TypeScript, Vite, Tailwind CSS, Recharts, HTML5 video + canvas.
**Backend** - Python 3.10+, FastAPI, Pydantic v2, OpenCV, NumPy, WebSockets.
**ML (optional extras)** - PyTorch, Ultralytics YOLO, ONNX Runtime.
**Infra** - Docker, Docker Compose, GitHub Actions, Make.

The core pipeline depends only on `numpy` and `opencv-python-headless`. Torch and
Ultralytics are **optional extras** (`pip install -e ".[ml]"`), so a clean machine
gets a working system in under a minute.

## 6. Folder structure

```
autonomous-vision-platform/
├── apps/
│   ├── backend/            FastAPI application (routers, schemas, middleware)
│   └── frontend/           React + Vite dashboard
├── ml/
│   ├── detection/          detector interface, YOLO / classical / demo backends, NMS
│   ├── lanes/              lane pipeline and polynomial fitting
│   ├── traffic_signs/      sign and traffic-light recognition
│   ├── depth/              monocular depth backends
│   ├── tracking/           Kalman filter + ByteTrack-style tracker
│   └── risk/               collision-risk heuristic
├── datasets/
│   ├── adapters/           KITTI, BDD100K, CULane, TuSimple, GTSRB, GTSDB, folder
│   ├── configs/            per-dataset YAML (paths configurable, no absolute paths)
│   └── sample/             generated sample media (git-ignored)
├── inference/              pipeline orchestration, frame sources, job manager
├── evaluation/             detection / lane / tracking / depth metrics + reports
├── configs/                default, cpu, gpu runtime profiles
├── scripts/                setup, sample generation, benchmark, evaluation CLIs
├── tests/{unit,integration,e2e}
├── docker/                 Dockerfiles and nginx config
├── docs/                   architecture, API, datasets, testing, deployment, safety
└── .github/workflows/      lint, typecheck, test, build, security
```

## 7. Installation

Requirements: Python 3.10+, Node 18+, `make`. GPU is optional.

```bash
git clone <your-fork> autonomous-vision-platform
cd autonomous-vision-platform
cp .env.example .env
make install          # backend (editable) + frontend deps + sample media
make dev              # backend :8000 and frontend :5173
```

`make install` never downloads model weights. See [Model setup](#9-model-setup).

## 8. Dataset setup

No dataset is redistributed with this repository. Each adapter reads a YAML config in
`datasets/configs/` whose `root` you point at your own licensed copy.

| Dataset | Adapter | License | URL |
| --- | --- | --- | --- |
| KITTI | `kitti` | CC BY-NC-SA 3.0 | https://www.cvlibs.net/datasets/kitti/ |
| BDD100K | `bdd100k` | BDD100K License | https://bdd-data.berkeley.edu/ |
| CULane | `culane` | CC BY-NC 4.0 | https://xingangpan.github.io/projects/CULane.html |
| TuSimple | `tusimple` | Apache-2.0 (annotations) | https://github.com/TuSimple/tusimple-benchmark |
| GTSRB / GTSDB | `gtsrb` / `gtsdb` | CC0 1.0 | https://benchmark.ini.rub.de/ |
| Cityscapes | `folder` | Cityscapes License | https://www.cityscapes-dataset.com/ |
| Mapillary Vistas | `folder` | Mapillary Research License | https://www.mapillary.com/dataset/vistas |

```bash
export AVP_DATASET_ROOT=/data/driving
curl -s localhost:8000/api/datasets | python -m json.tool   # shows what is present
```

Full walkthrough: [docs/dataset-guide.md](docs/dataset-guide.md).

## 9. Model setup

```bash
pip install -e ".[ml]"            # torch + ultralytics + onnxruntime
python scripts/download_models.py --detector yolov8n --depth midas_small
```

`download_models.py` fetches only from an explicit allowlist of published model URLs,
verifies SHA-256 when a checksum is recorded, and writes to `$AVP_MODEL_DIR`
(default `./models`). It never executes downloaded content. If a model is missing the
API reports `status: "unavailable"` on `/api/models` with the exact remediation
command.

Trade-offs and alternatives: [docs/model-selection.md](docs/model-selection.md).

## 10. CPU usage

The CPU profile is the default and is what CI runs:

```bash
AVP_CONFIG_PROFILE=cpu AVP_INFERENCE_MODE=classical make dev
```

On a modern laptop core the classical pipeline processes 640x384 frames at roughly
60-90 FPS (measured: ~64 FPS end-to-end on the bundled sample, p50 latency ~15 ms).
Use `AVP_FRAME_SKIP=1` to halve the load on slower machines.

## 11. GPU usage

```bash
AVP_CONFIG_PROFILE=gpu AVP_DEVICE=cuda AVP_INFERENCE_MODE=real make dev
# or
make docker-up-gpu
```

Requires NVIDIA drivers and the NVIDIA Container Toolkit. The pipeline checks
`torch.cuda.is_available()` at startup and falls back to CPU with a warning rather
than crashing; confirm what actually happened via `GET /api/models` →
`device_resolved`. GPU support is entirely optional.

## 12. Running locally

```bash
make dev          # backend + frontend with reload
make backend      # backend only, http://localhost:8000/docs
make frontend     # frontend only, http://localhost:5173
make sample       # regenerate the synthetic sample video
make test         # unit + integration
make lint typecheck
make benchmark
```

## 13. Docker usage

```bash
make docker-build
make docker-up            # frontend :5173, backend :8000
make docker-up-gpu        # adds the NVIDIA runtime profile
make docker-down
```

Both images run as a non-root user and declare healthchecks. See
[docs/deployment.md](docs/deployment.md).

## 14. API reference

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | liveness |
| GET | `/ready` | readiness (503 when a stage is unavailable) |
| GET | `/metrics` | Prometheus text metrics |
| GET | `/api/config` | effective runtime configuration (secrets redacted) |
| POST | `/api/inference/image` | single-image inference |
| POST | `/api/inference/video` | upload a video, create a job |
| POST | `/api/inference/start` | start a job from a sample/upload/dataset source |
| POST | `/api/inference/stop` | stop a running job |
| GET | `/api/inference/jobs` | list jobs |
| GET | `/api/inference/{job_id}` | job status |
| GET | `/api/results/{job_id}` | aggregated results (JSON export) |
| GET | `/api/models` | model registry state, versions, availability |
| GET | `/api/datasets` | configured datasets and their availability |
| GET | `/api/media/{scheme}/{file}` | serve sample/upload media for playback |
| WS | `/ws/inference/{job_id}` | live frame event stream |

Interactive OpenAPI docs at `/docs`. Schemas and examples: [docs/api.md](docs/api.md).

## 15. Evaluation

```bash
python scripts/run_eval.py --dataset kitti --split val --limit 200 --out reports/
python scripts/benchmark.py --video datasets/sample/sample_drive.mp4 --frames 300
```

Produces `metrics.json` (machine-readable) plus `report.md` (human-readable) covering
precision, recall, F1, mAP@0.5 and mAP@[.5:.95], mean IoU, lane accuracy/F1,
MOTA/MOTP/IDF1, depth AbsRel/RMSE/delta thresholds, latency percentiles, FPS and peak
memory. Metrics the selected dataset cannot support are reported as `null` with a
reason, never estimated. The report leads with the backend and calibration state,
because a score is uninterpretable without them.

## 16. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `/ready` returns 503 | model weights missing in `real` mode | run `scripts/download_models.py`, or set `AVP_INFERENCE_MODE=classical` |
| `/ready` says `degraded` | a backend was substituted | check `GET /api/models` → `degraded_reason` |
| WebSocket closes immediately | unknown job id | create the job first via `POST /api/inference/start` |
| Overlays misaligned with video | stale frontend build | hard-refresh; the canvas resizes via `ResizeObserver` |
| `cv2` import error on Linux | headless system libs missing | install `opencv-python-headless` (the default), not `opencv-python` |
| Upload rejected with 413 | file exceeds `AVP_MAX_UPLOAD_MB` | raise the limit in `.env` |
| Distances look wrong | camera is uncalibrated | set `AVP_CAMERA_FOCAL_PX`; until then `metric: false` |

More: [docs/troubleshooting.md](docs/troubleshooting.md).

## 17. Known limitations

- **Monocular depth is not metric** without calibration. Geometric estimation assumes
  a class-average object height and a level road; error grows quickly past ~40 m and
  with pitch changes. Reported as `metric: false`.
- **The classical detector is weak.** Road-plane contrast misses vehicles the same
  colour as the road and fires on strong shadows; vehicle sub-classes are inferred
  from blob geometry, so car/truck/bus confusion is common. Install the `ml` extras
  for usable accuracy.
- **Lane detection is classical** by default and degrades in rain, night, glare, worn
  markings and sharp curves. It reports low confidence and `ego_lane: "unknown"`
  instead of guessing. On the bundled sample it produces geometry on ~50% of frames.
- **Traffic-light state** needs colour-separable pixels; small or backlit lights
  return `unknown`.
- **Risk estimation is a heuristic** tuned for explainability, not accuracy, and has
  not been validated against any safety standard.
- **TTC** is emitted only when the object is closing with acceptable depth quality;
  otherwise `null`. Range rates above 55 m/s are treated as artefacts and discarded.
- Track IDs may switch after long full occlusions (no re-identification embedding).
- E2E tests need Playwright browsers installed locally.

## 18. Future improvements

- Learned lane models (UFLD / CLRNet) behind the existing `LaneDetector` interface.
- A camera-calibration workflow (checkerboard + horizon estimation) to unlock metric depth.
- Re-identification embeddings for occlusion-robust track continuity.
- ONNX/TensorRT export path and a batched offline evaluation runner.
- Multi-camera and temporal-fusion experiments.

## License

MIT - see [LICENSE](LICENSE). Datasets and model weights carry their own licenses.
