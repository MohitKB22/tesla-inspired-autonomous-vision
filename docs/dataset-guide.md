# Dataset Guide

> Research / Simulation Only — Not for Real-World Driving.

**No dataset ships with this repository.** Each adapter reads a root directory you
point at your own licensed copy. This page records what each dataset provides,
its licence, and the layout the adapter expects.

## Quick start

```bash
export AVP_DATASET_ROOT=/data/driving          # where your copies live
curl -s localhost:8000/api/datasets | python -m json.tool   # what is present
python scripts/run_eval.py --list                            # same, from the CLI
```

Every adapter reports `available: false` plus a `setup_hint` until its files are
in place. Nothing is downloaded automatically.

## What each dataset gives you

| Dataset | Detection | Lanes | Signs | Depth | Tracking | Licence |
| --- | :-: | :-: | :-: | :-: | :-: | --- |
| **BDD100K** | ✅ | ✅ | ✅ | — | ✅ | BDD100K (research) |
| **KITTI** | ✅ | — | — | ✅ | ✅ | CC BY-NC-SA 3.0 |
| **CULane** | — | ✅ | — | — | — | CC BY-NC 4.0 |
| **TuSimple** | — | ✅ | — | — | — | Apache-2.0 (annotations) |
| **GTSDB** | ✅ | — | ✅ | — | — | CC0 1.0 |
| **GTSRB** | — | — | ✅ | — | — | CC0 1.0 |
| **sample** | — | — | — | — | — | MIT (generated here) |

**Start with BDD100K** if you only pick one. It is dashcam footage with vehicles,
pedestrians, traffic lights *and* signs, across day/night and weather — which is
exactly where the classical backends fall down, so it shows you the real gap.

---

## BDD100K

Register at <https://bdd-data.berkeley.edu/> and accept the licence.

```
$AVP_DATASET_ROOT/bdd100k/
├── images/100k/{train,val,test}/*.jpg
├── labels/det_20/det_train.json
├── labels/det_20/det_val.json
└── labels/lane/masks/{train,val}/*.png     # optional
```

Downloads: *100K Images* (~5.3 GB) and *Detection 2020 Labels* (~55 MB).

```bash
python scripts/run_eval.py --dataset bdd100k --split val --limit 500 --out reports/
```

Traffic-light colour lives in the `trafficLightColor` attribute and maps straight
onto the platform's `light_state`, which makes BDD100K the right choice for
evaluating light-state recognition.

The train-split label JSON indexes 70k records into memory. Prefer `val` unless
you have the RAM.

## KITTI

<https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d> —
**non-commercial use only.**

```
$AVP_DATASET_ROOT/kitti/
├── training/image_2/000000.png ...
├── training/label_2/000000.txt ...
└── testing/image_2/000000.png ...
```

Downloads: *Left colour images of object data set* (12 GB), *Training labels*
(5 MB).

KITTI ships one labelled directory; the adapter partitions it deterministically
(even indices → `val`, odd → `train`). KITTI has no sign or light classes, so
those metrics are reported as `null` rather than estimated.

## CULane

<https://xingangpan.github.io/projects/CULane.html> — non-commercial.

```
$AVP_DATASET_ROOT/culane/
├── driver_23_30frame/05151649_0422.MP4/00000.jpg
├── driver_23_30frame/05151649_0422.MP4/00000.lines.txt
└── list/{train,val,test}.txt
```

Each `.lines.txt` holds one line per boundary as `x1 y1 x2 y2 ...`; points with a
negative x mean "no lane pixel at this row" and are dropped.

CULane's nine scenario categories (normal, crowded, night, no-line, shadow, arrow,
dazzle, curve, crossroad) are where the classical lane pipeline's limits become
concrete. Expect acceptable results on *normal* and poor results on *night*,
*no-line* and *dazzle*.

## TuSimple

<https://github.com/TuSimple/tusimple-benchmark>

```
$AVP_DATASET_ROOT/tusimple/
├── clips/...
└── label_data_*.json
```

JSON-lines with `h_samples` (row positions) and per-lane x arrays; `-2` marks an
absent point.

## GTSDB and GTSRB

<https://benchmark.ini.rub.de/> — CC0, public domain.

**GTSDB** (detection, full frames):

```
$AVP_DATASET_ROOT/gtsdb/
├── gt.txt                # filename;x1;y1;x2;y2;class_id
└── 00000.ppm ...
```

**GTSRB** (classification, pre-cropped signs):

```
$AVP_DATASET_ROOT/gtsrb/
├── 00000/00000_00000.ppm    # class 0 (speed limit 20)
└── ... through 00042/
```

GTSRB is for training or evaluating the optional sign *classifier*, not the
detector. Its 43 class indices map to platform sign types via
`ml/traffic_signs/labels.py`.

## Cityscapes, Mapillary Vistas, and your own footage

Use the generic `folder` adapter — any directory of images, with optional
YOLO-format labels in a sibling `labels/` directory:

```yaml
# datasets/configs/my_data.yaml
name: my_data
adapter: folder
license: "your data - check before use"
url: ""
root: "${AVP_DATASET_ROOT}/my_recordings"
options:
  recursive: true
```

The file name becomes the dataset name; it appears in `/api/datasets`
immediately.

## The bundled sample

`datasets/sample/` is the only "dataset" in the repository, and it contains no
third-party data: `scripts/make_sample_video.py` renders a synthetic road scene
procedurally.

```bash
python scripts/make_sample_video.py --force
```

It produces `sample_drive.mp4` (12 s, 640×384, 25 fps) plus 30 extracted frames
for image-based evaluation.

**It is synthetic.** It is genuinely useful for verifying the pipeline runs
end-to-end, for UI work, and as a deterministic E2E fixture. Accuracy measured on
it says **nothing** about real-world performance — use KITTI or BDD100K for that,
and the evaluation report says so on every run.

## Adding an adapter

1. Subclass `DatasetAdapter` in `datasets/adapters/`.
2. Declare `supports` honestly — it drives which metrics get computed and which
   are reported as `null`.
3. Implement `validate_layout()` (a cheap structural check) and `iter_samples()`.
4. Register the class in `ADAPTER_REGISTRY`.
5. Add `datasets/configs/<name>.yaml` with the licence, URL and expected layout.

The API, evaluation runner and CLI pick it up with no further changes.

## Licence compliance

- **Do not redistribute** any dataset with your fork. `.gitignore` excludes
  `datasets/local/`.
- **Non-commercial licences** (KITTI, CULane) mean exactly that.
- **Registration-gated** datasets (BDD100K) require each user to accept the terms
  themselves.
- Record the licence in your config file so it appears in `/api/datasets` and in
  every evaluation report.
