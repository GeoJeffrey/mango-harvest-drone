"""Write a train/val/test split CSV for the ripeness dataset.

Usage:
    python scripts/make_ripeness_split.py --data data/ripeness --out data/splits/ripeness_grouped.csv
    python scripts/make_ripeness_split.py --data data/ripeness --naive --out data/splits/ripeness_naive.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from mango_harvest.data_split import grouped_split, scan_image_folder, source_key


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="ImageFolder root with one sub-folder per class")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--naive", action="store_true", help="per-file random split (leaky; for comparison only)")
    args = ap.parse_args()

    files = scan_image_folder(args.data)
    split = grouped_split(files, seed=args.seed, grouped=not args.naive)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "class", "filename", "source"])
        for name, rows in split.items():
            for cls, fname in rows:
                w.writerow([name, cls, fname, source_key(fname)])

    print(f"Wrote {out}  ({'naive per-file' if args.naive else 'grouped by source photo'})")
    sources = {}
    for name, rows in split.items():
        counts = Counter(c for c, _ in rows)
        sources[name] = {source_key(f) for _, f in rows}
        print(f"  {name:5s} {len(rows):5d} images  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    leak = len(sources["train"] & sources["test"])
    print(f"  source photos shared by train and test: {leak}")


if __name__ == "__main__":
    main()
