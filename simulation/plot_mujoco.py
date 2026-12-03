"""Figures for the MuJoCo closed-loop experiment.

python simulation/plot_mujoco.py scene     # what the simulator renders (RGB, exact depth, ground truth)
python simulation/plot_mujoco.py results   # outcomes + distance error from results/mujoco_episodes.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mujoco_orchard import SceneRenderer, build_scene  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"rule-based": "#f47230", "PID": "#257de0"}


def scene() -> None:
    model, fruit = build_scene(np.random.default_rng(3), Path("data/sim_assets/figure"))
    r = SceneRenderer(model)
    f = fruit[0]
    r.set_pose(f.pos + np.array([-0.9, 0.12, -0.05]), 0.1)
    bgr, depth, seg = r.render()
    d = np.clip(depth, 0, 3.0)
    depth_vis = cv2.applyColorMap((255 * (1 - d / 3.0)).astype(np.uint8), cv2.COLORMAP_MAGMA)
    gt = (bgr * 0.35).astype(np.uint8)
    for fi in fruit:
        gid = [i for i in range(model.ngeom) if r.geom_name(i) == fi.geom_name][0]
        mask = seg == gid
        if mask.any():
            gt[mask] = (60, 200, 60) if fi.ripe else (60, 60, 230)
            ys, xs = np.nonzero(mask)
            cv2.putText(
                gt,
                "ripe" if fi.ripe else "not ripe",
                (int(xs.min()), max(14, int(ys.min()) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    def cap(img, text):
        bar = np.full((32, img.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
        return np.vstack([bar, img])

    gap = np.full((480 + 32, 8, 3), 255, np.uint8)
    out = np.hstack(
        [
            cap(bgr, "(a) rendered camera view"),
            gap,
            cap(depth_vis, "(b) exact depth (bright = near)"),
            gap,
            cap(gt, "(c) ground truth: fruit identity + ripeness"),
        ]
    )
    cv2.imwrite(
        "docs/figures/mujoco_scene.jpg",
        cv2.resize(out, (out.shape[1] * 3 // 4, out.shape[0] * 3 // 4), interpolation=cv2.INTER_AREA),
        [cv2.IMWRITE_JPEG_QUALITY, 88],
    )
    print("wrote docs/figures/mujoco_scene.jpg")


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def results() -> None:
    res = json.loads(Path("results/mujoco_episodes.json").read_text())["results"]
    plt.rcParams.update(
        {"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2}
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})

    rangings = ["midas", "size"]
    labels = {"midas": "MiDaS distance", "size": "fruit-size distance"}
    x = np.arange(len(rangings))
    for i, ctl in enumerate(["rule-based", "PID"]):
        vals, lo, hi = [], [], []
        for rg in rangings:
            s = res[f"{ctl} | {rg}"]["summary"]
            n, k = s["episodes"], round(s["success_rate"] * s["episodes"])
            vals.append(100 * k / n)
            lw, up = wilson(k, n)
            lo.append(100 * lw)
            hi.append(100 * up)
        xs = x + (i - 0.5) * 0.34
        a1.bar(xs, vals, width=0.32, color=COLORS[ctl], label=ctl)
        a1.errorbar(
            xs,
            vals,
            yerr=[np.subtract(vals, lo), np.subtract(hi, vals)],
            fmt="none",
            ecolor=INK2,
            elinewidth=1,
            capsize=3,
        )
        for xx, v in zip(xs, vals, strict=True):
            a1.text(
                xx,
                v + 2 if v < 12 else 2,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                color=INK if v < 12 else "white",
                fontsize=9,
                fontweight="bold",
            )
    n_eps = res["PID | size"]["summary"]["episodes"]
    a1.set_xticks(x, [labels[r] for r in rangings])
    a1.set_ylim(0, 100)
    a1.set_ylabel("Successful approaches (%)")
    a1.set_title(f"Closed loop with real perception, {n_eps} episodes each (95% CI)", loc="left", fontsize=11)
    a1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)

    # Distance error: every configuration logs both estimates against exact depth on every frame.
    for j, method in enumerate(["midas", "size"]):
        pts = [
            res[k]["summary"]["distance_error"][method]["median_abs_rel_error"] * 100
            for k in res
            if res[k]["summary"]["distance_error"][method]
        ]
        a2.scatter([j] * len(pts), pts, s=40, color=["#f47230", "#257de0"][j], zorder=3)
        a2.text(j + 0.08, np.median(pts), f"{np.median(pts):.0f}%", va="center", color=INK, fontsize=10)
    a2.set_xticks([0, 1], ["MiDaS (calibrated)", "fruit size"])
    a2.set_xlim(-0.5, 1.5)
    a2.set_ylim(0, None)
    a2.set_ylabel("Median distance error (% of true distance)")
    a2.set_title("Distance error vs exact depth (one dot per run set)", loc="left", fontsize=11)
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig("docs/figures/mujoco_results.png", dpi=150, facecolor="white")
    print("wrote docs/figures/mujoco_results.png")


if __name__ == "__main__":
    {"scene": scene, "results": results}[sys.argv[1]]()
