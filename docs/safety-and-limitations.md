# Safety and Limitations

> **Research / Simulation Only — Not for Real-World Driving.**

This is the most important document in the repository. Everything else describes
what the platform does; this describes what it is *not*, and where its outputs
stop being trustworthy.

---

## 1. What this system is

A **perception research and simulation platform**. It reads prerecorded video and
images, runs a staged computer-vision pipeline over them, and reports what it
found — with an explicit statement of how confident it is and why.

## 2. What this system is not

- **Not an autonomous driving system.** There is no planning, no control, no
  actuation.
- **Not an ADAS product.** It has not been designed, tested, or validated as a
  driver-assistance feature.
- **Not safety-certified.** No part of it has been assessed against ISO 26262
  (functional safety), ISO 21448 / SOTIF (safety of the intended functionality),
  UNECE R79/R157, or any equivalent standard.
- **Not a measurement instrument.** Distances are estimates from an uncalibrated
  monocular camera unless you explicitly configure a calibration.

### No vehicle control exists

The repository contains **no code that can actuate a vehicle**: no CAN bus
interface, no steering, throttle or brake commands, no drive-by-wire integration.
This is enforced mechanically — `.github/workflows/security.yml` fails the build
if identifiers matching vehicle-control patterns appear anywhere in the source.

## 3. Where the outputs stop being trustworthy

### Distance estimation

| Condition | Behaviour |
| --- | --- |
| No `AVP_CAMERA_FOCAL_PX` configured | `metric: false`. Values are *relative*, derived from an assumed 60° field of view. Useful for ordering objects, not for measuring them. |
| Calibrated | `metric: true`, but still subject to every error below. |

Error sources, roughly in order of magnitude:

1. **Class-height priors.** The geometric estimator assumes an average height per
   class (1.50 m for a car). A hatchback and a large SUV at the same distance
   produce estimates differing by ~30%.
2. **Flat-road assumption.** Braking pitch, speed bumps, crests and dips all bias
   the ground-plane relation. There is no IMU to correct for it.
3. **Distance itself.** Error grows super-linearly. Past roughly 40 m, treat the
   number as an ordering rather than a value.
4. **Truncation and occlusion.** A partially-visible object breaks the height
   relation; `quality` is reduced but the estimate is still approximate.

MiDaS, when enabled, predicts *relative inverse depth*. Its absolute scale comes
from per-frame alignment against the geometric estimator — so it inherits the
geometric backend's calibration status and **cannot** upgrade an uncalibrated run
to a metric one.

### Lane detection

The bundled lane detector is classical (colour + gradient thresholding, a
perspective warp, sliding-window search, polynomial fit). It degrades in:

- rain, snow, spray and standing water
- night, tunnels, and low sun directly ahead
- worn, absent, or temporarily-repainted markings
- construction zones with conflicting line sets
- sharp curves that exit the warp trapezoid

When evidence is weak it returns `degraded: true`, an empty `lanes` list,
`ego_lane: "unknown"`, and a `reason` string. **It does not extrapolate geometry
it cannot see.** On the bundled synthetic sample it produces geometry on roughly
half of frames; on real footage expect wide variation by condition.

`ego_lane` reports the vehicle's position *within its own lane* (left of centre /
centred / right of centre). It does **not** report which numbered lane of the
carriageway the vehicle occupies — a single forward monocular camera cannot
determine that reliably, so the platform does not claim to.

### Object detection

- **Classical backend** (default, no weights): road-plane contrast, motion
  segmentation, HOG pedestrians, and colour/shape signs. Substantially less
  accurate than a trained detector. Vehicle sub-classes are inferred from blob
  geometry, so car/truck/bus confusion is common. Misses vehicles the same colour
  as the road; fires on strong shadows.
- **YOLO backend** (optional): trained on COCO, not driving data. Expect a domain
  gap on dashcam footage — small and distant objects, night, rain. COCO has no
  general traffic-sign class; only "stop sign" maps across.

### Traffic lights and signs

Lamp state comes from HSV colour mass. Small, distant, backlit, or
motion-blurred lights return `unknown`. Sign *type* is inferred from colour and
contour shape; **sign contents cannot be read** without a trained classifier, so
speed-limit values stay `null` unless one is configured.

An honest `unknown` is always preferred to a confident guess. A wrong "green" is
far more damaging than a missing reading.

### Tracking

Motion-only association with no appearance embedding. IDs can switch after a long
full occlusion, or when two same-class objects cross. The constant-velocity model
lags hard braking and sharp cut-ins by a few frames.

### Collision risk

**The risk model is a transparent heuristic, not a safety function.** It exists to
make the pipeline's temporal reasoning visible and inspectable.

Rules it enforces:

1. **Proximity alone never produces HIGH.** A parked car a metre to the side is
   not a collision risk. HIGH requires the object to be inside the predicted ego
   path *and* closing.
2. **HIGH requires temporal evidence.** A track must survive
   `min_track_age_frames` (default 3) before it can reach HIGH. A single-frame
   detection is capped at MEDIUM with a reason saying so.
3. **Poor input quality downgrades the state.** Below `quality_floor`, the level
   becomes `UNKNOWN` rather than a guess.
4. **Every assessment explains itself.** `reason` is always populated, and
   `factors` breaks down the score.

Known blind spots:

- It assumes the ego vehicle continues straight. It has no access to steering
  input, so an intentional lane change looks like an approaching hazard.
- TTC assumes constant relative velocity over the horizon.
- It inherits every depth error above. With an uncalibrated camera the distance
  thresholds are approximate.
- Range rates above 55 m/s are discarded as artefacts rather than trusted —
  which means a genuinely extreme closing speed would also be dropped.

## 4. The three execution modes

| Mode | What it means | How it is labelled |
| --- | --- | --- |
| `real` | Neural backends with downloaded weights | real results |
| `classical` | OpenCV backends, no weights needed | real results, lower accuracy |
| `demo` | **Synthetic detections unrelated to the input pixels** | `demo: true` in every payload; DEMO watermark drawn over the video |

Real and demo results are never mixed. If `real` mode cannot load its weights it
either fails loudly (`AVP_STRICT_MODELS=true`) or degrades to `classical` and
reports that through `GET /api/models` → `degraded_from` and in the dashboard
header. **A degraded run is never silent.**

## 5. Data protection

The platform processes video that may contain faces and licence plates. It does
not anonymise them. If you process real footage:

- Confirm you have a lawful basis for the processing.
- Consider blurring faces and plates before ingest.
- Note that uploads are written to `AVP_UPLOAD_DIR` and are not automatically
  deleted.
- The bundled sample is procedurally generated and contains no real people,
  vehicles or locations.

## 6. Reporting a safety-relevant defect

If you find a case where the platform reports something as certain that it should
not — a fabricated lane, a metric distance from an uncalibrated camera, a HIGH
risk with no temporal evidence — that is a **bug**, and one worth reporting with
the input that triggered it. Those invariants are the point of the design, and
several of them have regression tests in `tests/unit/test_risk.py` and
`tests/unit/test_lanes.py`.

## 7. Summary

Use this platform to study perception, compare approaches, build intuition, and
teach. Do not use it to make a decision that a person's safety depends on. It was
not built for that, it has not been validated for that, and it says so in every
payload it emits.
