"""Build the README results figure from results/*.json.

python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, GREY = "#257de0", "#b8b8b8"
SEQ = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

# Reported in the original project write-up: accuracy measured on all 3,211 images,
# i.e. including the images the model was trained on.
ORIGINAL_REPORTED_ACC = 0.9788


def main() -> None:
    grouped = json.loads(Path("results/ripeness_grouped.json").read_text())["test"]
    naive = json.loads(Path("results/ripeness_naive.json").read_text())["test"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})

    # (a) Same architecture, three evaluation protocols.
    # Dot plot rather than bars: the axis does not start at zero, and dots don't imply it should.
    rows = [
        ("Original report\n(scored on training images)", ORIGINAL_REPORTED_ACC, GREY),
        ("Held-out, random per-file split", naive["accuracy"], GREY),
        ("Held-out, split by source photo\n(this repo)", grouped["accuracy"], BLUE),
    ]
    y = np.arange(len(rows))[::-1]
    for yi, (_label, acc, color) in zip(y, rows, strict=True):
        ax1.plot([acc * 100], [yi], "o", markersize=10, color=color)
        ax1.text(acc * 100 + 0.35, yi, f"{acc:.1%}", va="center", color=INK, fontsize=10)
    ax1.set_yticks(y, [r[0] for r in rows])
    ax1.set_ylim(-0.6, len(rows) - 0.4)
    ax1.set_xlim(88, 100)
    ax1.set_xlabel("Ripeness accuracy (%)")
    ax1.set_title("Scoring on training images inflated accuracy", loc="left", fontsize=11, color=INK)
    ax1.grid(axis="both", color=GRID, linewidth=0.8)
    ax1.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax1.spines[s].set_visible(False)
    ax1.spines["bottom"].set_color(GRID)
    ax1.tick_params(length=0)

    # (b) Confusion matrix of the honest run.
    cm = np.array(grouped["confusion_matrix"])
    labels = ["not ripe", "ripe"]
    ax2.imshow(cm, cmap=SEQ, vmin=0)
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax2.text(
                j, i, str(v), ha="center", va="center", fontsize=13, color="#ffffff" if v > cm.max() * 0.55 else INK
            )
    ax2.set_xticks([0, 1], labels)
    ax2.set_yticks([0, 1], labels)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")
    ax2.set_title(f"Confusion matrix, test set (n={cm.sum()})", loc="left", fontsize=11, color=INK)
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.tick_params(length=0)

    fig.tight_layout()
    out = Path("docs/figures/ripeness_results.png")
    fig.savefig(out, dpi=160, facecolor="#ffffff")
    print("wrote", out)


if __name__ == "__main__":
    main()
