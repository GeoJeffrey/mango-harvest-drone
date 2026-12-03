"""Ripeness on orchard-scale crops: extract, label, and evaluate.

The ripeness classifier was trained on close-up fruit photos. A drone sees fruit as small,
partly occluded crops of orchard scenes. This script measures that domain gap.

  extract  Cut every labelled mango out of the detection dataset (never seen by the ripeness
           model) into data/orchard_crops/.
  shift    Label-free check: compare the classifier's confidence and predicted-ripe rate on
           orchard crops with its own held-out test set.
  label    Keyboard labelling tool: r = ripe, n = not ripe, u = unsure, b = back, q = quit.
           Labels are saved after every key press, so you can stop and resume.
  eval     Accuracy on the crops you labelled.

    python scripts/orchard_crops.py extract
    python scripts/orchard_crops.py shift
    python scripts/orchard_crops.py label     # ~300 crops is enough
    python scripts/orchard_crops.py eval
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

CROPS = Path("data/orchard_crops")
LABELS = Path("data/orchard_crops_labels.csv")


def extract(min_px: int, pad: float) -> None:
    import cv2

    CROPS.mkdir(parents=True, exist_ok=True)
    n = 0
    for split in ("train", "valid", "test"):
        root = Path("data/mango_detection") / split
        for img_path in sorted((root / "images").glob("*.jpg")):
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            for k, line in enumerate((root / "labels" / f"{img_path.stem}.txt").read_text().splitlines()):
                _, cx, cy, bw, bh = map(float, line.split())
                if bw * w < min_px or bh * h < min_px:
                    continue
                px, py = bw * w * pad, bh * h * pad
                x1, y1 = max(0, int((cx - bw / 2) * w - px)), max(0, int((cy - bh / 2) * h - py))
                x2, y2 = min(w, int((cx + bw / 2) * w + px)), min(h, int((cy + bh / 2) * h + py))
                cv2.imwrite(str(CROPS / f"{split}_{img_path.stem}_{k}.jpg"), img[y1:y2, x1:x2])
                n += 1
    print(f"wrote {n} crops (>= {min_px}px) to {CROPS}")


def _predict(paths: list[Path], weights: str) -> np.ndarray:
    """Return P(ripe) for each image path."""
    import torch
    from PIL import Image

    from mango_harvest.ripeness import build_model, eval_transform

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.to(device).eval()
    tf = eval_transform()
    probs = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            batch = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i : i + 64]]).to(device)
            probs.append(torch.softmax(model(batch), 1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def shift(weights: str) -> None:
    import matplotlib.pyplot as plt

    test_rows = [
        r for r in csv.DictReader(open("data/splits/ripeness_grouped.csv", encoding="utf-8")) if r["split"] == "test"
    ]
    test_paths = [Path("data/ripeness") / r["class"] / r["filename"] for r in test_rows]
    crop_paths = sorted(CROPS.glob("*.jpg"))
    p_test, p_crop = _predict(test_paths, weights), _predict(crop_paths, weights)
    conf_test, conf_crop = np.maximum(p_test, 1 - p_test), np.maximum(p_crop, 1 - p_crop)

    result = {
        "n_test_closeups": len(test_paths),
        "n_orchard_crops": len(crop_paths),
        "mean_confidence": {"closeup_test": float(conf_test.mean()), "orchard_crops": float(conf_crop.mean())},
        "share_confidence_below_0.8": {
            "closeup_test": float((conf_test < 0.8).mean()),
            "orchard_crops": float((conf_crop < 0.8).mean()),
        },
        "predicted_ripe_share": {
            "closeup_test": float((p_test > 0.5).mean()),
            "orchard_crops": float((p_crop > 0.5).mean()),
        },
        "note": "Label-free domain-shift indicators. Lower confidence on orchard crops suggests the close-up "
        "training photos don't fully represent what a drone sees. Accuracy needs labels (see `label`).",
    }
    Path("results/orchard_domain_shift.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.linspace(0.5, 1.0, 26)
    ax.hist(
        conf_test,
        bins=bins,
        density=True,
        histtype="step",
        lw=2,
        color="#257de0",
        label=f"close-up test photos (n={len(conf_test)})",
    )
    ax.hist(
        conf_crop,
        bins=bins,
        density=True,
        histtype="step",
        lw=2,
        color="#f47230",
        label=f"orchard crops (n={len(conf_crop)})",
    )
    ax.set_xlabel("Classifier confidence (probability of the predicted class)")
    ax.set_ylabel("Density")
    ax.set_title("The classifier is less sure of itself on orchard crops", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig("docs/figures/orchard_domain_shift.png", dpi=150, facecolor="white")
    print("wrote docs/figures/orchard_domain_shift.png")


def label() -> None:
    import cv2

    done = {}
    if LABELS.exists():
        done = {r["file"]: r["label"] for r in csv.DictReader(open(LABELS, encoding="utf-8"))}
    paths = sorted(CROPS.glob("*.jpg"))
    random.Random(0).shuffle(paths)  # random order so any prefix is a fair sample
    todo = [p for p in paths if p.name not in done]
    print(f"{len(done)} labelled, {len(todo)} to go.  r = ripe, n = not ripe, u = unsure, b = back, q = quit")
    history: list[str] = []
    i = 0
    while i < len(todo):
        p = todo[i]
        img = cv2.imread(str(p))
        scale = 320 / max(img.shape[:2])
        view = cv2.resize(
            img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST if scale > 2 else cv2.INTER_AREA
        )
        cv2.imshow("label: r=ripe  n=not ripe  u=unsure  b=back  q=quit", view)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b") and history:
            done.pop(history.pop(), None)
            i -= 1
        elif key in (ord("r"), ord("n"), ord("u")):
            done[p.name] = {ord("r"): "ripe", ord("n"): "not_ripe", ord("u"): "unsure"}[key]
            history.append(p.name)
            i += 1
        else:
            continue
        with open(LABELS, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "label"])
            w.writerows(sorted(done.items()))
        print(f"\r{len(done)} labelled", end="")
    cv2.destroyAllWindows()
    print()


def evaluate(weights: str) -> None:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

    rows = [r for r in csv.DictReader(open(LABELS, encoding="utf-8")) if r["label"] != "unsure"]
    if len(rows) < 30:
        raise SystemExit(f"only {len(rows)} usable labels; label at least ~150 first")
    y = np.array([1 if r["label"] == "ripe" else 0 for r in rows])
    p = (_predict([CROPS / r["file"] for r in rows], weights) > 0.5).astype(int)
    closeup = json.loads(Path("results/ripeness_grouped.json").read_text())["test"]
    result = {
        "n_labelled": len(rows),
        "orchard_crops": {
            "accuracy": float(accuracy_score(y, p)),
            "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "confusion_matrix_rows_true_not_ripe_ripe": confusion_matrix(y, p, labels=[0, 1]).tolist(),
        },
        "closeup_test_for_comparison": {k: closeup[k] for k in ("accuracy", "balanced_accuracy")},
    }
    Path("results/orchard_ripeness_eval.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["extract", "shift", "label", "eval"])
    ap.add_argument("--weights", default="weights/ripeness_resnet34.pt")
    ap.add_argument("--min-px", type=int, default=24, help="skip crops smaller than this")
    ap.add_argument("--pad", type=float, default=0.12)
    args = ap.parse_args()
    {
        "extract": lambda: extract(args.min_px, args.pad),
        "shift": lambda: shift(args.weights),
        "label": label,
        "eval": lambda: evaluate(args.weights),
    }[args.command]()


if __name__ == "__main__":
    main()
