# Model Selection

> Research / Simulation Only — Not for Real-World Driving.

Why each backend exists, what it costs, and when to switch.

## The default is deliberate

A clean clone runs in `classical` mode with **no downloaded weights**. That is a
product decision, not an oversight:

- `pip install -e .` pulls ~60 MB. Adding torch makes it ~2.5 GB.
- The dashboard, streaming, tracking, risk and evaluation are all fully
  exercisable without a neural detector.
- A first run that works in 60 seconds is worth more than one that scores better
  but requires a coffee break and a GPU.

Switch to `real` when you need accuracy, and the platform will tell you clearly
whether it succeeded.

---

## Detection

| Backend | Accuracy | CPU speed | Setup | Use when |
| --- | --- | --- | --- | --- |
| `classical` | low | ~13 ms | none | default; CI; UI work |
| `yolov8n` | good | ~45 ms | `make models` | best CPU accuracy/cost |
| `yolov8s` | better | ~110 ms | `make models` | GPU available |
| `yolov8m` | best | ~280 ms | `make models` | offline evaluation |
| `demo` | n/a | ~1 ms | none | tests and UI fixtures only |

### The classical detector

Four independent signals, combined:

1. **Road-plane contrast** (primary). Models the road surface rather than the
   background over time, so it works with a **moving** camera — the normal dashcam
   case, where MOG2 sees the entire frame as foreground. Road colour is the
   *median* of the lower-centre wedge, which ignores vehicles and markings as long
   as asphalt is the plurality. Distance is measured in CIELAB, which approximates
   perceptual difference far better than BGR and so needs one threshold across
   lighting conditions.
2. **Motion segmentation** (MOG2). Contributes only when the camera is roughly
   static. Needs ~12 frames of burn-in.
3. **HOG + linear SVM** for pedestrians, on a downscaled frame.
4. **Colour/shape** in HSV for traffic lights and signs.

Confidence is capped well below 1.0 throughout — a geometry-based classifier has
no business claiming 99% certainty, and a regression test enforces it.

**What it misses:** vehicles the same colour as the road; anything in heavy shadow.
**What it hallucinates:** strong shadow bands; patchwork road repairs.
**What it confuses:** car/truck/bus, since sub-classes come from blob geometry.

### YOLO

Trained on COCO, not driving data. Two consequences worth knowing before you
quote a number from it:

- **Domain gap.** COCO images are not dashcam frames. Small, distant, night and
  rain-obscured objects are materially worse than benchmark figures suggest.
- **No general sign class.** COCO has "stop sign" and nothing else. For real sign
  coverage, finetune on GTSDB or BDD100K.

Weights are AGPL-3.0 (Ultralytics). Review the licence before shipping anything
built on them.

```bash
pip install -e ".[ml]"
python scripts/download_models.py --detector yolov8n
AVP_INFERENCE_MODE=real make backend
```

---

## Lanes

Only one backend ships: the classical pipeline. **No learned lane model is
bundled**, and substituting a fabricated one in `real` mode would misrepresent
accuracy — so `real` mode logs that it is using the classical backend rather than
pretending otherwise.

To add one (UFLD, CLRNet, LaneATT), implement `ml.base.LaneDetector` and register
it in `build_lane_detector`. Nothing downstream changes: the pipeline, API and
dashboard all consume `LaneResult`.

Expect a learned model to roughly double lane availability in adverse conditions.
The classical pipeline produces geometry on ~50% of frames on the bundled sample;
CULane's "night" and "no-line" categories are where the gap is widest.

---

## Depth

| Backend | Metric? | CPU speed | Setup |
| --- | --- | --- | --- |
| `geometric` | only if calibrated | ~0.1 ms | none |
| `midas` | only if calibrated | ~180 ms | export required |
| `none` | n/a | 0 | — |

### Geometric

Pinhole geometry with class-height priors. Fast, deterministic, and honest about
its assumptions. Default on CPU.

### MiDaS

Predicts **relative inverse depth**, not metres. Absolute scale comes from a
per-frame least-squares alignment against the geometric estimator. It therefore
**inherits the geometric backend's calibration status** — it cannot upgrade an
uncalibrated run to a metric one, and the code enforces that.

What it buys is robustness: it does not depend on class-height priors, truncation,
or the flat-road assumption. What it costs is ~180 ms per frame on CPU, which is
why the CPU profile selects `geometric`.

MiDaS is not auto-downloadable — it ships as a torch.hub checkpoint and must be
exported to TorchScript first:

```bash
python - <<'PY'
import torch
model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small").eval()
torch.jit.trace(model, torch.zeros(1, 3, 256, 256)).save("models/midas_small.pt")
PY
```

`scripts/download_models.py --depth` prints these instructions rather than
pretending it can fetch a ready-made file.

### Calibration is the big lever

Nothing in the depth stage is metric without `AVP_CAMERA_FOCAL_PX`. Switching
backends does not change that; only calibration does.

```bash
AVP_CAMERA_FOCAL_PX=1050 AVP_CAMERA_HEIGHT_M=1.4 make backend
```

Get the focal length from a checkerboard calibration (`cv2.calibrateCamera`) or
from the camera's spec sheet: `f_px = (image_width / sensor_width_mm) × focal_mm`.

---

## Tracking and risk

Neither has alternative backends, and both are identical across all three modes.

**Tracking quality depends on detection quality**, not on which tracker you use.
Improving the detector improves tracking; swapping trackers rarely does. If you
need occlusion-robust identity, the missing piece is a re-identification
embedding, not a different association algorithm.

**Risk is intentionally a heuristic.** A learned model would score better on any
benchmark and be useless for what this platform is for — showing *why* the system
reached a conclusion. See
[safety-and-limitations.md](safety-and-limitations.md) §3.

---

## Choosing a configuration

| Goal | Configuration |
| --- | --- |
| First run / demo | defaults (`classical`, CPU) |
| UI development | `AVP_INFERENCE_MODE=demo` — deterministic, ~1 ms/frame |
| CI | `classical` on CPU — no weights, no GPU, reproducible |
| Best CPU accuracy | `real` + `yolov8n` + `geometric` |
| Best overall | `real` + `yolov8s` + `midas` on CUDA, calibrated |
| Offline evaluation | `yolov8m`, `AVP_STRICT_MODELS=true`, batch over a dataset |

Always set `AVP_STRICT_MODELS=true` for benchmark runs. A silent fallback to the
classical backend would invalidate every number you collect.
