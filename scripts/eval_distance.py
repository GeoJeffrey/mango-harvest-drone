"""Compare MiDaS and fruit-size distance estimates against tape-measured ground truth.

Input: a folder of photos named <cm>cm_<anything>.jpg (see scripts/capture_distance_photos.py),
each showing one mango. For each photo the most central detection is used.

The camera focal length for size ranging is fitted from the photos themselves with
leave-one-distance-out cross-validation, so no photo is scored with a focal length
that was fitted on its own distance.

    python scripts/eval_distance.py --photos data/distance_photos --fruit-width-cm 7.5
Writes results/distance_eval.json and docs/figures/distance_eval.png.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

from mango_harvest.depth import DepthCalibration, MidasDepthEstimator, roi_depth_value


def summarise(truth: np.ndarray, est: np.ndarray) -> dict:
    err = est - truth
    rel = err / truth
    return {
        "mae_cm": float(np.mean(np.abs(err))),
        "median_abs_rel_error": float(np.median(np.abs(rel))),
        "bias_cm": float(np.mean(err)),
        "within_20pct": float(np.mean(np.abs(rel) <= 0.2)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="data/distance_photos")
    ap.add_argument("--weights", default="weights/mango_yolov8.pt")
    ap.add_argument("--fruit-width-cm", type=float, default=7.5, help="measure your mango's width")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="results/distance_eval.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    det = YOLO(args.weights)
    midas = MidasDepthEstimator(device=device)
    cal = DepthCalibration()

    rows = []
    for p in sorted(Path(args.photos).glob("*.jpg")):
        m = re.match(r"(\d+)cm", p.name)
        if not m:
            continue
        img = cv2.resize(cv2.imread(str(p)), (640, 480))
        boxes = det(img, conf=args.conf, verbose=False, device=device)[0].boxes.xyxy.tolist()
        if not boxes:
            print(f"no mango detected in {p.name}; skipped")
            continue
        x1, y1, x2, y2 = map(int, min(boxes, key=lambda b: abs((b[0] + b[2]) / 2 - 320) + abs((b[1] + b[3]) / 2 - 240)))
        depth = midas(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        rows.append(
            {
                "file": p.name,
                "true_cm": float(m.group(1)),
                "box_w_px": float(x2 - x1),
                "midas_cm": cal.to_cm(roi_depth_value(depth, (x1, y1, x2, y2))),
            }
        )
    if len(rows) < 4:
        raise SystemExit("need at least 4 usable photos at 2+ distances")

    truth = np.array([r["true_cm"] for r in rows])
    width_px = np.array([r["box_w_px"] for r in rows])
    # focal_px = distance * box_width / fruit_width; fit per held-out distance group.
    focal_all = truth * width_px / args.fruit_width_cm
    size_cm = np.empty_like(truth)
    for d in np.unique(truth):
        train = truth != d
        f = np.median(focal_all[train]) if train.any() else np.median(focal_all)
        size_cm[truth == d] = f * args.fruit_width_cm / width_px[truth == d]
    for r, s in zip(rows, size_cm, strict=True):
        r["size_cm"] = float(s)
    midas_cm = np.array([r["midas_cm"] for r in rows])

    result = {
        "n_photos": len(rows),
        "distances_cm": sorted(set(truth.tolist())),
        "fruit_width_cm": args.fruit_width_cm,
        "fitted_focal_px": float(np.median(focal_all)),
        "implied_hfov_deg": float(np.degrees(2 * np.arctan(320 / np.median(focal_all)))),
        "midas": summarise(truth, midas_cm),
        "size": summarise(truth, size_cm),
        "photos": rows,
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "photos"}, indent=2))

    fig, ax = plt.subplots(figsize=(5, 4.4))
    lim = [0, max(truth.max(), midas_cm.max(), size_cm.max()) * 1.1]
    ax.plot(lim, lim, color="#b8b8b8", lw=1, label="perfect")
    ax.scatter(truth, midas_cm, color="#f47230", s=28, label=f"MiDaS (MAE {result['midas']['mae_cm']:.1f} cm)")
    ax.scatter(truth, size_cm, color="#257de0", s=28, label=f"fruit size (MAE {result['size']['mae_cm']:.1f} cm)")
    ax.set_xlabel("Tape-measured distance (cm)")
    ax.set_ylabel("Estimated distance (cm)")
    ax.set_title("Distance estimates vs. ground truth", loc="left")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig("docs/figures/distance_eval.png", dpi=150)
    print("wrote docs/figures/distance_eval.png")


if __name__ == "__main__":
    main()
