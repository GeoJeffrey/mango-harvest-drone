"""Run the perception pipeline on an image, a video file, or a camera.

Examples:
    python scripts/run_pipeline.py --source data/mango_detection/test/images/mango_167.jpg --save out.jpg
    python scripts/run_pipeline.py --source 0                 # webcam
    python scripts/run_pipeline.py --source clip.mp4 --save out.mp4 --no-show

Keys while a window is open: q = quit, d = toggle depth view.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from mango_harvest.pipeline import HarvestPipeline, PipelineConfig
from mango_harvest.viz import depth_colormap, draw_hud

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="image/video path or camera index")
    ap.add_argument("--mango-weights", default="weights/mango_yolov8.pt")
    ap.add_argument("--ripeness-weights", default="weights/ripeness_resnet34.pt")
    ap.add_argument("--stem-weights", default="weights/stem_yolov8.pt", help="'' to disable")
    ap.add_argument("--device", default=None, help="cuda / cpu (auto if omitted)")
    ap.add_argument("--cut-distance", type=float, default=25.0)
    ap.add_argument("--save", default=None, help="output image or .mp4 path")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    if args.device is None:
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = PipelineConfig(
        mango_weights=args.mango_weights,
        ripeness_weights=args.ripeness_weights,
        stem_weights=args.stem_weights or None,
        device=args.device,
        cut_distance_cm=args.cut_distance,
    )
    pipe = HarvestPipeline(cfg)
    size = cfg.frame_size

    if Path(args.source).suffix.lower() in IMAGE_EXTS:
        frame = cv2.resize(cv2.imread(args.source), size)
        res = pipe.process(frame)
        hud = draw_hud(frame, res)
        for f in res.fruits:
            state = "?" if f.is_ripe is None else ("ripe" if f.is_ripe else "not ripe")
            print(
                f"fruit {f.track_id}: {state} ({f.ripeness_conf:.0%}), "
                f"~{f.distance_cm:.0f} cm, box={f.box.as_tuple()}"
            )
        if res.guidance:
            print("guidance:", res.guidance.describe())
        if args.save:
            cv2.imwrite(args.save, hud)
            print("saved", args.save)
        if not args.no_show:
            cv2.imshow("mango-harvest", hud)
            cv2.waitKey(0)
        return

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {args.source}")
    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, size) if args.save else None
    show_depth, fps, t_last = False, 0.0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, size)
            res = pipe.process(frame)
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_last, 1e-6))
            t_last = now
            hud = draw_hud(frame, res, fps)
            if writer:
                writer.write(hud)
            if not args.no_show:
                cv2.imshow("mango-harvest", depth_colormap(res.depth) if show_depth else hud)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("d"):
                    show_depth = not show_depth
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
