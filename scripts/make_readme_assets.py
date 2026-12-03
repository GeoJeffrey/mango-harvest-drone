"""Generate every image and GIF used in the README from real model outputs.

    python scripts/make_readme_assets.py

Writes to docs/figures/:
  pipeline_gallery.gif   pipeline HUD on held-out test images
  approach_sim.gif       synthetic camera push-in on one test image, guidance updating per frame
  detection_grid.jpg     detector predictions vs. ground truth on held-out test images
  depth_examples.jpg     MiDaS depth maps
  training_curves.png    ripeness training loss and validation balanced accuracy
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from mango_harvest.geometry import Box
from mango_harvest.pipeline import HarvestPipeline, PipelineConfig
from mango_harvest.viz import depth_colormap, draw_hud

TEST = Path("data/mango_detection/test")
OUT = Path("docs/figures")
GALLERY_IDS = [167, 164, 161, 163, 157, 160]
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"


def load(i: int, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(cv2.imread(str(TEST / "images" / f"mango_{i}.jpg")), size)


def gt_boxes(i: int, w: int, h: int) -> list[Box]:
    boxes = []
    for line in (TEST / "labels" / f"mango_{i}.txt").read_text().splitlines():
        _, cx, cy, bw, bh = map(float, line.split())
        boxes.append(
            Box(int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h))
        )
    return boxes


def save_gif(frames: list[np.ndarray], path: Path, ms: int, width: int) -> None:
    pil = []
    for f in frames:
        h = int(f.shape[0] * width / f.shape[1])
        pil.append(
            Image.fromarray(cv2.cvtColor(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        )
    pil = [p.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for p in pil]
    pil[0].save(path, save_all=True, append_images=pil[1:], duration=ms, loop=0, optimize=True)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


def title_bar(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((30, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def gallery(pipe: HarvestPipeline) -> None:
    frames = []
    for i in GALLERY_IDS:
        pipe.reset()  # independent images: fresh tracks and no target lock
        frame = load(i, pipe.cfg.frame_size)
        res = pipe.process(frame)
        hud = draw_hud(frame, res)
        both = np.hstack([hud, np.full((hud.shape[0], 6, 3), 255, np.uint8), depth_colormap(res.depth)])
        frames.append(
            title_bar(
                both, f"held-out test image mango_{i}   |   left: detection + ripeness + guidance   right: MiDaS depth"
            )
        )
    save_gif(frames, OUT / "pipeline_gallery.gif", ms=1800, width=900)


def approach(pipe: HarvestPipeline, image_id: int = 164, steps: int = 36) -> None:
    """Simulate the camera moving toward the first target by cropping progressively tighter around it.

    This is a synthetic zoom on a still photo, used only to visualise how guidance updates frame by frame.
    """
    w, h = pipe.cfg.frame_size
    full = cv2.imread(str(TEST / "images" / f"mango_{image_id}.jpg"))
    H, W = full.shape[:2]
    pipe.reset()
    first = pipe.process(cv2.resize(full, (w, h)))
    if first.target is None:
        print("no ripe target in approach image; skipping GIF")
        return
    tcx, tcy = first.target.box.center
    tx, ty = tcx * W / w, tcy * H / h

    frames = []
    for k in range(steps):
        t = k / (steps - 1)
        scale = 1.0 - 0.72 * t  # crop size relative to the full image
        cw, ch = W * scale, H * scale
        # Centre drifts from the image centre to the target, like the drone yawing and climbing onto it.
        cx = (1 - t) * W / 2 + t * tx
        cy = (1 - t) * H / 2 + t * ty
        x0 = int(np.clip(cx - cw / 2, 0, W - cw))
        y0 = int(np.clip(cy - ch / 2, 0, H - ch))
        frame = cv2.resize(full[y0 : y0 + int(ch), x0 : x0 + int(cw)], (w, h))
        res = pipe.process(frame)
        frames.append(title_bar(draw_hud(frame, res), "simulated approach (synthetic zoom on a still test image)"))
        if res.guidance:
            print(f"  step {k:2d}: {res.guidance.describe()}  dx={res.guidance.dx} dy={res.guidance.dy}")
    frames += [frames[-1]] * 8  # hold the final frame
    save_gif(frames, OUT / "approach_sim.gif", ms=140, width=480)


def detection_grid(pipe: HarvestPipeline, ids: tuple[int, ...] = (158, 224, 221, 155, 162, 156)) -> None:
    tiles = []
    for i in ids:
        img = cv2.imread(str(TEST / "images" / f"mango_{i}.jpg"))
        h, w = img.shape[:2]
        res = pipe.mango_detector(img, conf=pipe.cfg.conf_thresh, verbose=False, device=pipe.cfg.device)[0]
        preds = [Box(*map(int, b)) for b in res.boxes.xyxy.tolist()]
        gts = gt_boxes(i, w, h)
        for b in gts:
            cv2.rectangle(img, (b.x1, b.y1), (b.x2, b.y2), (255, 255, 255), 2)
        for b in preds:
            cv2.rectangle(img, (b.x1, b.y1), (b.x2, b.y2), (0, 200, 255), 2)
        tiles.append(title_bar(img, f"mango_{i}: {len(gts)} labelled, {len(preds)} detected"))
    gap_v = np.full((tiles[0].shape[0], 6, 3), 255, np.uint8)
    rows = [np.hstack([tiles[r * 3], gap_v, tiles[r * 3 + 1], gap_v, tiles[r * 3 + 2]]) for r in range(2)]
    grid = np.vstack([rows[0], np.full((6, rows[0].shape[1], 3), 255, np.uint8), rows[1]])
    legend = np.full((40, grid.shape[1], 3), 236, np.uint8)
    for x, color, text in ((12, (255, 255, 255), "hand-labelled (ground truth)"), (300, (0, 200, 255), "detected")):
        cv2.rectangle(legend, (x, 12), (x + 26, 30), color, 3)
        cv2.putText(legend, text, (x + 36, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(
        legend,
        f"conf >= {pipe.cfg.conf_thresh}",
        (470, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (100, 100, 100),
        1,
        cv2.LINE_AA,
    )
    grid = np.vstack([legend, grid])
    cv2.imwrite(str(OUT / "detection_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", OUT / "detection_grid.jpg")


def depth_examples(pipe: HarvestPipeline, ids: tuple[int, ...] = (167, 157, 161)) -> None:
    cols = []
    for i in ids:
        img = cv2.imread(str(TEST / "images" / f"mango_{i}.jpg"))
        depth = depth_colormap(pipe.depth(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        cols.append(np.vstack([img, np.full((6, img.shape[1], 3), 255, np.uint8), depth]))
    gap = np.full((cols[0].shape[0], 6, 3), 255, np.uint8)
    out = np.hstack([cols[0], gap, cols[1], gap, cols[2]])
    out = cv2.resize(out, (out.shape[1] * 2 // 3, out.shape[0] * 2 // 3), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "depth_examples.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", OUT / "depth_examples.jpg")


def training_curves() -> None:
    hist = json.loads(Path("results/ripeness_grouped.json").read_text())["history"]
    ep = [h["epoch"] for h in hist]
    plt.rcParams.update(
        {"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2}
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    series = [
        ([h["train_loss"] for h in hist], "Training loss", None),
        ([h["val_balanced_accuracy"] * 100 for h in hist], "Validation balanced accuracy (%)", None),
    ]
    for ax, (ys, title, _) in zip(axes, series, strict=True):
        ax.plot(ep, ys, color=BLUE, linewidth=2, marker="o", markersize=4)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Epoch")
        ax.grid(color=GRID, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(length=0)
    best = max(hist, key=lambda h: h["val_balanced_accuracy"])
    axes[1].plot(
        [best["epoch"]],
        [best["val_balanced_accuracy"] * 100],
        "o",
        markersize=11,
        markerfacecolor="none",
        markeredgecolor=INK,
        markeredgewidth=1.5,
    )
    axes[1].set_title(
        f"Validation balanced accuracy (%), ○ = kept (epoch {best['epoch']})",
        loc="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=150, facecolor="white")
    print("wrote", OUT / "training_curves.png")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = HarvestPipeline(PipelineConfig(device=device))
    gallery(pipe)
    approach(pipe)
    detection_grid(pipe)
    depth_examples(pipe)
    training_curves()


if __name__ == "__main__":
    main()
