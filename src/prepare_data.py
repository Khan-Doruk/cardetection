"""Build fixed train/val/test splits from the MIO-TCD classification set.

Usage:
    python src/prepare_data.py --root C:/Users/doruk/datasets/mio-tcd --cap 12000

Writes data/splits/{train,val,test}.csv (path,label) and data/splits/summary.txt.
Every class is split 80/10/10; classes larger than --cap are randomly sampled down
to --cap first, so the huge car class does not drown out the rest.
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from classes import CLASSES, MIO_TO_PROJECT

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="C:/Users/doruk/datasets/mio-tcd")
ap.add_argument("--cap", type=int, default=12000, help="max images per project class (0 = no cap)")
ap.add_argument("--seed", type=int, default=488)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "splits"))
args = ap.parse_args()

rng = random.Random(args.seed)
train_dir = Path(args.root) / "train"
by_class = {c: [] for c in CLASSES}
found = Counter()
for folder in sorted(p for p in train_dir.iterdir() if p.is_dir()):
    files = sorted(folder.glob("*.jpg"))
    found[folder.name] = len(files)
    if folder.name in MIO_TO_PROJECT:
        by_class[MIO_TO_PROJECT[folder.name]] += files

splits = {"train": [], "val": [], "test": []}
lines = ["MIO-TCD folders found:"] + [f"  {k}: {v}" for k, v in found.items()]
lines += [f"\nPer project class (cap {args.cap}, seed {args.seed}): available -> used (train / val / test)"]
for c in CLASSES:
    files = by_class[c][:]
    rng.shuffle(files)
    used = files[: args.cap] if args.cap else files
    n = len(used)
    n_val, n_test = n // 10, n // 10
    parts = {"val": used[:n_val], "test": used[n_val:n_val + n_test], "train": used[n_val + n_test:]}
    for s, fs in parts.items():
        splits[s] += [(str(f.relative_to(args.root)).replace("\\", "/"), c) for f in fs]
    lines.append(f"  {c}: {len(files)} -> {n} ({len(parts['train'])} / {len(parts['val'])} / {len(parts['test'])})")

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for s, rows in splits.items():
    rng.shuffle(rows)
    with open(out / f"{s}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label"])
        w.writerows(rows)
lines.append(f"\nTotals: " + ", ".join(f"{s} {len(r)}" for s, r in splits.items()))
(out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
