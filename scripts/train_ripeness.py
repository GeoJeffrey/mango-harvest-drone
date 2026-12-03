"""Fine-tune ResNet34 for ripe / not_ripe classification and evaluate once on the test split.

Model selection uses the validation split only; the test split is touched once,
after training, by the best-on-validation checkpoint.

Usage:
    python scripts/train_ripeness.py --data data/ripeness --split data/splits/ripeness_grouped.csv \
        --out weights/ripeness_resnet34.pt --results results/ripeness_grouped.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

from mango_harvest.ripeness import CLASS_NAMES, build_model, eval_transform, train_transform


class SplitDataset(Dataset):
    def __init__(self, root: Path, rows: list[tuple[str, str]], transform) -> None:
        self.items = [(root / cls / fname, CLASS_NAMES.index(cls)) for cls, fname in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label


def read_split(path: str) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "test": []}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["split"]].append((row["class"], row["filename"]))
    return out


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device, non_blocking=True)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    prec, rec, f1, support = precision_recall_fscore_support(y, p, labels=[0, 1], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(2)
        },
        "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist(),
        "confusion_matrix_labels": list(CLASS_NAMES),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True, help="where to save the best-on-val state_dict")
    ap.add_argument("--results", required=True, help="JSON file for metrics")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    root = Path(args.data)
    split = read_split(args.split)
    loaders = {
        name: DataLoader(
            SplitDataset(root, rows, train_transform() if name == "train" else eval_transform()),
            batch_size=args.batch_size,
            shuffle=(name == "train"),
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0,
        )
        for name, rows in split.items()
    }
    print({k: len(v.dataset) for k, v in loaders.items()})

    model = build_model(pretrained=True).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val, history = -1.0, []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimiser.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimiser.step()
            running += loss.item() * y.size(0)
            seen += y.size(0)
        yv, pv = predict(model, loaders["val"], device)
        val_bal = balanced_accuracy_score(yv, pv)
        history.append({"epoch": epoch, "train_loss": running / seen, "val_balanced_accuracy": float(val_bal)})
        flag = ""
        if val_bal > best_val:
            best_val = val_bal
            torch.save(model.state_dict(), args.out)
            flag = "  * saved"
        print(f"epoch {epoch:2d}  loss {running / seen:.4f}  val_bal_acc {val_bal:.4f}{flag}")

    model.load_state_dict(torch.load(args.out, map_location=device, weights_only=True))
    yt, pt = predict(model, loaders["test"], device)
    result = {
        "split_file": Path(args.split).name,
        "hyperparameters": {k: getattr(args, k) for k in ("epochs", "batch_size", "lr", "seed")},
        "sizes": {k: len(v.dataset) for k, v in loaders.items()},
        "best_val_balanced_accuracy": float(best_val),
        "test": metrics(yt, pt),
        "history": history,
        "train_seconds": round(time.time() - t0, 1),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(result, indent=2))
    t = result["test"]
    print(f"\nTEST  acc {t['accuracy']:.4f}  balanced {t['balanced_accuracy']:.4f}")
    print(f"confusion (rows=true {CLASS_NAMES}): {t['confusion_matrix']}")


if __name__ == "__main__":
    main()
