"""Render the README demo: input | pipeline HUD | MiDaS depth, side by side.

    python scripts/make_demo.py --image data/mango_detection/test/images/mango_167.jpg --out docs/figures/demo.jpg
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

from mango_harvest.pipeline import HarvestPipeline, PipelineConfig
from mango_harvest.viz import depth_colormap, draw_hud


def caption(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((34, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="data/mango_detection/test/images/mango_167.jpg")
    ap.add_argument("--out", default="docs/figures/demo.jpg")
    ap.add_argument("--ripeness-weights", default="weights/ripeness_resnet34.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = HarvestPipeline(PipelineConfig(device=device, ripeness_weights=args.ripeness_weights))
    frame = cv2.resize(cv2.imread(args.image), pipe.cfg.frame_size)
    res = pipe.process(frame)

    panels = [
        caption(frame, "(a) input"),
        caption(draw_hud(frame, res), "(b) detection + ripeness + guidance"),
        caption(depth_colormap(res.depth), "(c) MiDaS relative depth (bright = near)"),
    ]
    gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
    out = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    cv2.imwrite(args.out, out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", args.out)
    for f in res.fruits:
        print(f"  track {f.track_id}: ripe={f.is_ripe} conf={f.ripeness_conf:.2f} dist={f.distance_cm:.0f}cm")
    if res.guidance:
        print("  guidance:", res.guidance.describe())


if __name__ == "__main__":
    main()
