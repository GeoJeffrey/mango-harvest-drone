"""Leakage-free train/val/test split for the ripeness dataset.

The dataset is a Roboflow export: one source photo can appear several times as
different augmented copies, e.g.

    ripe_healthy_012_jpg.rf.3f9a...jpg
    ripe_healthy_012_jpg.rf.b71c...jpg

A random per-file split puts near-identical copies on both sides of the split and
inflates test accuracy. We therefore group files by their source photo (the part
before ".rf.") and split whole groups, stratified by class.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
_RF_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$", re.IGNORECASE)


def source_key(filename: str) -> str:
    """Identify the source photo an (augmented) file came from."""
    stem = Path(filename).stem
    return _RF_SUFFIX.sub("", stem)


def grouped_split(
    files_by_class: dict[str, list[str]],
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    grouped: bool = True,
) -> dict[str, list[tuple[str, str]]]:
    """Split files into train/val/test.

    Returns {"train": [(class, filename), ...], "val": [...], "test": [...]}.
    With grouped=False every file is its own group, giving the naive random split
    (kept only to measure how much leakage inflates the score).
    """
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")

    rng = random.Random(seed)
    out: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "test": []}

    for cls in sorted(files_by_class):
        groups: dict[str, list[str]] = defaultdict(list)
        for f in sorted(files_by_class[cls]):
            groups[source_key(f) if grouped else f].append(f)

        keys = sorted(groups)
        rng.shuffle(keys)
        n = len(keys)
        n_train = round(n * fractions[0])
        n_val = round(n * fractions[1])
        parts = {
            "train": keys[:n_train],
            "val": keys[n_train : n_train + n_val],
            "test": keys[n_train + n_val :],
        }
        for split, split_keys in parts.items():
            for k in split_keys:
                out[split].extend((cls, f) for f in groups[k])
    return out


def scan_image_folder(root: str | Path) -> dict[str, list[str]]:
    """Map class-folder name -> image filenames for an ImageFolder-style directory."""
    root = Path(root)
    return {
        d.name: sorted(p.name for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        for d in sorted(root.iterdir())
        if d.is_dir()
    }
