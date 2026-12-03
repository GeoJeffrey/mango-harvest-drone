"""Fine-tune YOLOv8 for mango detection (Ultralytics).

Defaults match the `train_args` stored inside the released weights:
YOLOv8m (COCO-pretrained), 150 epochs, batch 16, lr0 0.01, 640x640 input, seed 0.

Usage:
    python scripts/train_detector.py --data configs/mango_detection.yaml
"""

from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/mango_detection.yaml")
    ap.add_argument("--model", default="yolov8m.pt", help="COCO-pretrained starting point")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--name", default="mango_yolov8m")
    args = ap.parse_args()

    YOLO(args.model).train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        seed=args.seed,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
