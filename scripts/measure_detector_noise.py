"""Measure how noisy the detector's boxes are on held-out data, to parameterise the simulator.

For every ground-truth mango in the split, find the best-overlapping prediction (IoU >= 0.5).
Reports per-fruit miss rate and, for matched fruit, centre error and size error relative to
the true box size.

    python scripts/measure_detector_noise.py --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from mango_harvest.geometry import Box, iou


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/mango_yolov8.pt")
    ap.add_argument("--data", default="data/mango_detection")
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.45, help="the pipeline's operating threshold")
    ap.add_argument("--out", default="results/detector_noise.json")
    args = ap.parse_args()

    model = YOLO(args.weights)
    img_dir = Path(args.data) / args.split / "images"
    lbl_dir = Path(args.data) / args.split / "labels"
    dx, dy, dw, dh, sizes = [], [], [], [], []
    n_gt = n_matched = n_pred = 0

    for img_path in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gts = []
        for line in (lbl_dir / f"{img_path.stem}.txt").read_text().splitlines():
            _, cx, cy, bw, bh = map(float, line.split())
            gts.append(
                Box(int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h))
            )
        res = model(img, conf=args.conf, verbose=False)[0]
        preds = [Box(*map(int, b)) for b in res.boxes.xyxy.tolist()]
        n_gt += len(gts)
        n_pred += len(preds)
        for g in gts:
            if not preds:
                continue
            p = max(preds, key=lambda b: iou(g, b))
            if iou(g, p) < 0.5:
                continue
            n_matched += 1
            dx.append((p.center[0] - g.center[0]) / g.width)
            dy.append((p.center[1] - g.center[1]) / g.height)
            dw.append(np.log(p.width / g.width))
            dh.append(np.log(p.height / g.height))
            sizes.append(g.width)

    result = {
        "split": args.split,
        "conf": args.conf,
        "ground_truth_fruit": n_gt,
        "matched_iou50": n_matched,
        "per_fruit_miss_rate": 1 - n_matched / n_gt,
        "centre_error_std_frac_of_box": float(np.std(np.r_[dx, dy])),
        "centre_error_mean_frac_of_box": [float(np.mean(dx)), float(np.mean(dy))],
        "log_width_error_std": float(np.std(dw)),
        "log_height_error_std": float(np.std(dh)),
        "log_width_error_mean": float(np.mean(dw)),
        "median_true_box_width_px": float(np.median(sizes)),
        "note": "Matched = best prediction with IoU >= 0.5. Fractions are relative to the true box size.",
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
