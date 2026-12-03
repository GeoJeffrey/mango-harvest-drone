"""Evaluate the mango detector on the held-out test split and write metrics to JSON.

Usage:
    python scripts/eval_detector.py --weights weights/mango_yolov8.pt --data configs/mango_detection.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/mango_yolov8.pt")
    ap.add_argument("--data", default="configs/mango_detection.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.001, help="low conf for mAP, as is standard")
    ap.add_argument("--out", default="results/detector_test.json")
    args = ap.parse_args()

    m = YOLO(args.weights).val(data=args.data, split=args.split, conf=args.conf, verbose=False, plots=False)
    rd = m.results_dict
    result = {
        "split": args.split,
        "precision": rd["metrics/precision(B)"],
        "recall": rd["metrics/recall(B)"],
        "mAP50": rd["metrics/mAP50(B)"],
        "mAP50_95": rd["metrics/mAP50-95(B)"],
        "speed_ms_per_image": m.speed,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
