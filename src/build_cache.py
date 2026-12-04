"""Resize every image in the splits once and store them as uint8 arrays.

Each crop is padded to a square (so long buses and trucks are not cut off), then
resized to --size x --size. Output: <root>/cache_<size>/{train,val,test}.npz with
X (N, size, size, 3) uint8 and y (N,) int64.

Usage: python src/build_cache.py --size 128
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from classes import CLASSES

PAD = (124, 116, 104)  # ImageNet mean colour, so padding looks "neutral" after normalisation


def load(args):
    path, size = args
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = max(w, h)
    sq = Image.new("RGB", (s, s), PAD)
    sq.paste(im, ((s - w) // 2, (s - h) // 2))
    return np.asarray(sq.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="C:/Users/doruk/datasets/mio-tcd")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--splits", default=str(Path(__file__).resolve().parent.parent / "data" / "splits"))
    a = ap.parse_args()
    out = Path(a.root) / f"cache_{a.size}"
    out.mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        rows = list(csv.DictReader(open(Path(a.splits) / f"{split}.csv", encoding="utf-8")))
        with ProcessPoolExecutor(max_workers=16) as ex:
            X = np.stack(list(ex.map(load, [(f"{a.root}/{r['path']}", a.size) for r in rows], chunksize=256)))
        y = np.array([CLASSES.index(r["label"]) for r in rows], dtype=np.int64)
        np.savez(out / f"{split}.npz", X=X, y=y)
        print(split, X.shape, np.bincount(y, minlength=len(CLASSES)).tolist(), flush=True)


if __name__ == "__main__":
    main()
