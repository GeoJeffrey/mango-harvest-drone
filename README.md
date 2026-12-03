# Mango Harvesting Drone: Perception Pipeline

[![tests](https://github.com/GeoJeffrey/mango-harvest-drone/actions/workflows/tests.yml/badge.svg)](https://github.com/GeoJeffrey/mango-harvest-drone/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A vision system for a drone that harvests mangoes by itself. From a single RGB camera it answers three questions for every fruit in view: **where is it**, **is it ready to pick**, and **how far away is it**. It then turns the answers into flight-guidance commands.

Research-assistant project · in development · validated on images and webcam; simulation (AirSim / Unreal Engine) in progress.

![Pipeline output: input, detections with ripeness and guidance, MiDaS depth](docs/figures/demo.jpg)

<sub>Output of <code>scripts/make_demo.py</code> on a held-out test image (<code>mango_167</code>, never used in training), unedited. The target is the nearest fruit judged ripe (69% confidence, ~16 cm). It is inside the 25 cm cut distance but off-centre, so guidance says <i>yaw right, descend</i> rather than cut. Some calls are debatable: the partly blushed fruit at top right are labelled not ripe, an example of the gap between close-up training photos and orchard-scale crops (see <a href="#limitations">Limitations</a>). Distances are calibrated MiDaS estimates, not measurements.</sub>

## Pipeline

```
 camera frame (640x480)
        │
        ├─► YOLOv8m ── mango boxes ──┬─► crop ─► ResNet34 ─► ripe / not ripe
        │                            │
        ├─► MiDaS-small ─ relative ──┴─► median depth in box ─► per-fruit tracker (EMA)
        │   depth map                                        ─► 2-point calibration ─► cm
        │
        └─► YOLOv8n "branch" detector ─► nearest branch above a ripe fruit ─► cut point (optional)

 nearest ripe fruit ─► target ─► dx, dy, distance ─► YAW / CLIMB / DESCEND / APPROACH / HOLD
```

| Stage | Model | Output |
|---|---|---|
| Detection | YOLOv8m fine-tuned on 225 orchard images (1 class) | bounding boxes |
| Ripeness | ResNet34 (ImageNet pre-trained), 2 classes | `ripe` / `not_ripe` + confidence |
| Depth | MiDaS-small (zero-shot, not fine-tuned) | relative inverse depth, mapped to cm |
| Guidance | rule-based visual servoing | discrete flight commands |

A fruit becomes a target only if it is detected **and** classified ripe. The nearest one is chosen. The drone yaws and climbs until the fruit is inside a dead-zone around the image centre, then moves forward until the estimated distance falls below the cut threshold (25 cm).

## Results

### Detection (YOLOv8m)

Evaluated with `scripts/eval_detector.py` on the 24-image held-out test split (227 mango instances), never used in training or model selection:

| Split | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| **Test** (held out) | **0.816** | **0.671** | **0.711** | **0.427** |
| Validation | 0.889 | 0.717 | 0.766 | 0.457 |

Inference: ~22 ms/image on an RTX 3060 Laptop GPU. Recall is the weak point: dense clusters and leaf occlusion cause missed fruit (see [Limitations](#limitations)).

### Ripeness classification (ResNet34)

Trained with `scripts/train_ripeness.py` (ImageNet-pretrained, Adam lr 1e-4, 15 epochs, batch 32, flip/rotate/colour-jitter augmentation). The checkpoint is chosen on validation balanced accuracy, and the test split is scored once at the end. The split groups files by **source photo**, so augmented copies of one image never land on both sides (2,277 / 467 / 467 images).

| Test set (n = 467) | Precision | Recall | F1 |
|---|---|---|---|
| ripe (pick) | 0.911 | 0.973 | 0.941 |
| not ripe (leave) | 0.948 | 0.839 | 0.890 |
| **Accuracy** | | | **0.923** (balanced 0.906) |

**What matters for a harvester is ripe precision:** 28 of 174 not-ripe fruit (16%) were labelled ripe, so roughly 1 in 11 "pick" decisions would take the wrong fruit. Ripe fruit is rarely missed (8 of 293). For deployment, a stricter confidence threshold on the `ripe` class would trade recall for precision.

**Why this differs from the 97.9% in my original write-up.** That figure was computed on all 3,211 images, including the ones the model was trained on. As a control I also trained on a naive random per-file split: it scored 92.1%, essentially the same as the grouped split. So the inflation came from scoring on training data, not from augmented copies crossing the split. Both runs used a single seed; with n = 467 the 95% interval on accuracy is about ±2.5 points, so the two held-out numbers are indistinguishable. Full metrics and logs: [`results/`](results/).

![Ripeness results](docs/figures/ripeness_results.png)

### Depth

MiDaS has no metric ground truth in this dataset, so depth is evaluated only qualitatively so far. The two-point calibration (0.95 → 20 cm, 0.78 → 60 cm, measured against a tape measure with the project webcam) gives a usable *approach / in range* cue at 20–60 cm. It isn't a metric range finder. Measuring its error against AirSim's ground-truth depth is the next experiment ([simulation/README.md](simulation/README.md)).

## Engineering notes

Things I found and fixed while turning the prototype scripts into this package:

- **Evaluation on training data.** The original ripeness accuracy (97.9%) was computed on the whole dataset, training images included. There was no held-out split. The dataset is also a Roboflow export in which 27% of files are augmented copies of another photo. [`data_split.py`](src/mango_harvest/data_split.py) therefore splits by source photo, and a unit test checks that no source photo crosses splits. Retraining gives 92.3% on truly unseen photos (see [Results](#ripeness-classification-resnet34)).
- **Validation numbers reported as test numbers.** The detection metrics in my earlier write-up (P 0.889, mAP@0.5 0.769) match the *validation* split. On the held-out test split, mAP@0.5 is 0.711. Both are reported above, and every number in this README is regenerated by a script and stored in `results/`.
- **Shared depth state across fruits.** The prototype smoothed distance with a single moving average shared by *all* detections, so every fruit's distance was blended with the previous fruit's, and guidance used whichever fruit was processed last. [`tracking.py`](src/mango_harvest/tracking.py) now gives each fruit an IoU-matched track with its own filter, and guidance uses the target's own distance. There is a regression test for this.
- **Cut trigger only when centred.** The prototype fired the cutter whenever *any* ripe fruit was within range, every frame. `Guidance.ready_to_cut` now requires the target to be both in range and centred.
- **Model card corrections.** The metadata stored in the weight files showed that the detector is YOLOv8m (150 epochs), not the YOLOv8n stated in my earlier write-up. It also showed that the "stem" model was trained on a `Branch` class, so it finds branches rather than peduncles. Its cut points are therefore only a rough proxy.

## Repository layout

```
src/mango_harvest/      library: geometry, depth, tracking, guidance, ripeness, pipeline, viz
scripts/                train / evaluate / run / make figures
configs/                YOLO dataset config
tests/                  unit tests for all model-free logic (run in CI without a GPU)
results/                metrics JSON + training logs behind every number in this README
data/splits/            the exact train/val/test file lists used
hardware/pluto/         experimental flight integration for a Pluto nano-drone
simulation/             AirSim settings + frame bridge, Unreal environment notes
experiments/stereo/     abandoned two-webcam stereo approach, and why
```

## Quick start

```bash
git clone https://github.com/GeoJeffrey/mango-harvest-drone.git
cd mango-harvest-drone
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # or CPU wheels
pip install -e ".[ml,dev]"
```

Download the weights from the [latest release](https://github.com/GeoJeffrey/mango-harvest-drone/releases) into `weights/`:

| File | Model |
|---|---|
| `mango_yolov8.pt` | mango detector (YOLOv8m) |
| `ripeness_resnet34.pt` | ripeness classifier, trained on the grouped split |
| `stem_yolov8.pt` | branch detector (YOLOv8n), optional |

```bash
python scripts/run_pipeline.py --source data/mango_detection/test/images/mango_167.jpg --save out.jpg
python scripts/run_pipeline.py --source 0              # webcam; press d to toggle depth view
pytest -q                                              # unit tests (no GPU or weights needed)
```

MiDaS is fetched from `torch.hub` (`intel-isl/MiDaS`) on first run.

## Reproducing the results

```bash
# 1. leakage-free split (grouped by source photo), plus the naive split for comparison
python scripts/make_ripeness_split.py --data data/ripeness --out data/splits/ripeness_grouped.csv
python scripts/make_ripeness_split.py --data data/ripeness --naive --out data/splits/ripeness_naive.csv

# 2. train + test the ripeness classifier (about 8 min per run on an RTX 3060 Laptop GPU)
python scripts/train_ripeness.py --data data/ripeness --split data/splits/ripeness_grouped.csv \
    --out weights/ripeness_resnet34.pt --results results/ripeness_grouped.json

# 3. detector: evaluate released weights, or retrain
python scripts/eval_detector.py --weights weights/mango_yolov8.pt --split test
python scripts/train_detector.py

# 4. figures
python scripts/make_figures.py && python scripts/make_demo.py
```

On Windows, if training fails with *"The paging file is too small"*, pass `--workers 0` or `--workers 2`.

## Data

Both datasets come from public sources and are not re-hosted here. Download them and place them as shown:

```
data/mango_detection/{train,valid,test}/{images,labels}   # YOLO format, 158/43/24 images
data/ripeness/{ripe,not_ripe}/*.jpg                        # 2,031 ripe / 1,180 not ripe
```

- **Mango detection:** a public single-class mango dataset in YOLO format (225 orchard images, 512×512), re-split 158 / 43 / 24 into train / val / test.
- **Ripeness:** a public [Roboflow Universe](https://universe.roboflow.com/) mango export with the classes `unripe`, `breaking-stage`, `half-riping-stage`, `ripe`, `ripe_with_consumable_disease` and `overripe un-healthy`. These were merged into two folders: breaking, half-ripe, ripe and ripe-with-consumable-disease → `ripe`; unripe and overripe-unhealthy → `not_ripe`.

<!-- Source pages: add direct links and licenses here once confirmed. -->

The split CSVs in [`data/splits/`](data/splits/) list every file name, so the exact experiment can be rebuilt from a fresh download.

**What "not ripe" means.** The `not_ripe` class combines *unripe* fruit with *overripe / diseased* fruit (Alternaria, Aspergillus, Lasiodiplodia). The `ripe` class includes breaking-stage, half-ripe and ripe fruit, some with minor consumable disease. So the classifier really answers *"is this fruit worth picking now?"*, which is what the harvester needs. It is not a pure maturity scale.

## Limitations

- **Small detection dataset.** 225 images; the test split has only 24 images, so detection metrics have wide confidence intervals.
- **Monocular depth is relative.** MiDaS output is normalised per frame, so the cm mapping shifts when the scene changes (e.g. sky vs. foliage background). The calibration is only valid near the conditions it was measured in.
- **Residual leakage risk.** Grouping removes augmented copies, but different photos of the same fruit taken in one session (same date prefix) may still be split across train and test.
- **Domain gap.** The ripeness crops are mostly close-up, well-lit fruit photos; crops from a drone camera in an orchard are smaller, blurrier and partially occluded.
- **Branch ≠ peduncle.** Cut points come from a branch detector and are a rough proxy for the actual stalk.
- **No field flights.** Everything above is image- and webcam-level. The Pluto integration in `hardware/pluto/` is experimental and not validated in vision-guided flight.

## Roadmap

- [ ] Complete closed-loop AirSim runs; measure ripe-target precision, approach success, and depth error against simulator ground truth
- [ ] Replace the two-point calibration with a per-frame scale fit (e.g. against known fruit size)
- [ ] Collect drone-viewpoint ripeness crops and re-evaluate on them
- [ ] Train a true peduncle detector; replace bang-bang control with a PID/IBVS controller
- [ ] Real-hardware flight tests

## Acknowledgements

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) · [MiDaS](https://github.com/isl-org/MiDaS) (Ranftl et al., TPAMI 2022) · ResNet (He et al., CVPR 2016) · [AirSim](https://github.com/microsoft/AirSim) · [plutocontrol](https://pypi.org/project/plutocontrol/)

## License

Code: MIT. Datasets and pre-trained backbones keep their original licenses.
