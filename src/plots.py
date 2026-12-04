"""Make slide figures from results/: curves, run comparison and confusion matrices.

Usage: python src/plots.py            -> results/figures/*.png
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from classes import CLASSES

R = Path(__file__).resolve().parent.parent / "results"
FIG = R / "figures"
FIG.mkdir(exist_ok=True)
NAMES = ["Car", "Pickup", "Van", "Large truck", "Bus", "Motorcycle"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def read_log(run):
    rows = list(csv.DictReader(open(R / run / "log.csv")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def curves(run, title):
    d = read_log(run)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(d["epoch"], d["train_loss"], "o-", ms=3, label="train")
    ax[0].plot(d["epoch"], d["val_loss"], "o-", ms=3, label="validation")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[1].plot(d["epoch"], d["train_acc"], "o-", ms=3, label="train")
    ax[1].plot(d["epoch"], d["val_acc"], "o-", ms=3, label="validation")
    ax[1].set(title="Accuracy", xlabel="epoch", ylim=(0.4, 1.0))
    ax[1].legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIG / f"curves_{run}.png")
    plt.close(fig)


def confusion(run, title, key="val_confusion"):
    m = json.load(open(R / run / "metrics.json"))
    if key not in m:
        return
    c = np.array(m[key], dtype=float)
    p = c / c.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(p, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{p[i, j] * 100:.0f}", ha="center", va="center", fontsize=9, color="white" if p[i, j] > 0.5 else "black")
    ax.set(xticks=range(len(c)), yticks=range(len(c)), xticklabels=NAMES, yticklabels=NAMES, xlabel="predicted", ylabel="true")
    ax.set_title(title, fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(FIG / f"confusion_{run}_{key.split('_')[0]}.png")
    plt.close(fig)


def comparison(prefix, title, ref=None, fname=None):
    rows = [r for r in csv.DictReader(open(R / "summary.csv")) if r["name"].startswith(prefix)]
    if ref:
        rows = [r for r in csv.DictReader(open(R / "summary.csv")) if r["name"] == ref] + rows
    if not rows:
        return
    names = [r["name"] for r in rows]
    f1 = np.array([float(r["val_macro_f1"]) for r in rows])
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(rows) + 1.2))
    colors = ["#888888" if n == ref else "#1a5fb4" for n in names]
    ax.barh(range(len(rows)), f1, color=colors)
    for i, v in enumerate(f1):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set(yticks=range(len(rows)), yticklabels=names, xlabel="validation macro-F1", title=title, xlim=(max(0, f1.min() - 0.05), 1.0))
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / (fname or f"compare_{prefix}.png"))
    plt.close(fig)


runs = sorted(p.name for p in R.iterdir() if (p / "metrics.json").exists())  # finished runs only
for run in runs:
    curves(run, run)
    confusion(run, run + "\nvalidation, % of each true class")
    confusion(run, run + "\ntest, % of each true class", key="test_confusion")
comparison("A", "Architecture comparison", fname="compare_architectures.png")
comparison("B", "Tuning: one change at a time from A3 (grey)", ref="A3_resnet18_pretrained_finetune", fname="compare_tuning.png")
print("figures:", len(list(FIG.glob("*.png"))))
