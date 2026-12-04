"""Evaluate a finished run on a split, save figures, and measure inference speed.

Usage: python src/evaluate.py --run B10_wd5e-3 --split test

Writes results/<run>/metrics_<split>.json and results/figures/{confusion,mistakes}_<run>_<split>.png.
Use --split test only for the final chosen model(s): the test set is looked at once.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from classes import CLASSES
from models import build_model

REPO = Path(__file__).resolve().parent.parent
NAMES = ["Car", "Pickup", "Van", "Large truck", "Bus", "Motorcycle"]
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--split", default="val", choices=["val", "test"])
ap.add_argument("--cache", default="C:/Users/doruk/datasets/mio-tcd/cache_128")
a = ap.parse_args()

cfg = json.loads((REPO / "results" / a.run / "config.json").read_text())
K = len(CLASSES)
dev = torch.device("cuda")
model = build_model(cfg["model"], K, cfg["dropout"])
model.load_state_dict(torch.load(REPO / "runs" / a.run / "best.pt", weights_only=True))
model = model.to(dev).eval().to(memory_format=torch.channels_last)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
size = cfg["size"]

d = np.load(f"{a.cache}/{a.split}.npz")
X, y = torch.from_numpy(d["X"]).permute(0, 3, 1, 2).contiguous(), d["y"]


def prep(xb, device=dev):
    x = xb.to(device).float()
    if size != 128:
        x = torch.nn.functional.interpolate(x, size=size, mode="bilinear", align_corners=False)
    m, s = mean.to(device), std.to(device)
    return ((x - m) / s).contiguous(memory_format=torch.channels_last)


preds, probs = [], []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for i in range(0, len(y), 512):
        out = model(prep(X[i:i + 512])).float().softmax(1)
        probs.append(out.cpu())
        preds.append(out.argmax(1).cpu())
p = torch.cat(preds).numpy()
conf = torch.cat(probs).max(1).values.numpy()
pr, rc, f1s, _ = precision_recall_fscore_support(y, p, labels=range(K), zero_division=0)
cm = confusion_matrix(y, p, labels=range(K))


# ---- inference speed ----
def timed(fn, n):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


speed = {}
with torch.no_grad():
    one, batch = prep(X[:1]), prep(X[:64])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        speed["gpu_ms_per_image_batch1"] = round(timed(lambda: model(one), 200) * 1000, 2)
        speed["gpu_images_per_sec_batch64"] = round(64 / timed(lambda: model(batch), 50))
    cpu_model = build_model(cfg["model"], K, cfg["dropout"])
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.eval()
    one_cpu = prep(X[:1], "cpu").contiguous()
    for _ in range(5):
        cpu_model(one_cpu)
    t = time.perf_counter()
    for _ in range(30):
        cpu_model(one_cpu)
    speed["cpu_ms_per_image_batch1"] = round((time.perf_counter() - t) / 30 * 1000, 1)

metrics = {"split": a.split, "n": int(len(y)), "acc": round(float((p == y).mean()), 4), "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
           "per_class": {c: {"precision": round(float(pr[i]), 4), "recall": round(float(rc[i]), 4), "f1": round(float(f1s[i]), 4), "n": int((y == i).sum())} for i, c in enumerate(CLASSES)},
           "confusion": cm.tolist(), "speed": speed, "params": sum(q.numel() for q in model.parameters())}
(REPO / "results" / a.run / f"metrics_{a.split}.json").write_text(json.dumps(metrics, indent=2))

# ---- figures ----
FIG = REPO / "results" / "figures"
FIG.mkdir(exist_ok=True)
pc = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
ax.imshow(pc, cmap="Blues", vmin=0, vmax=1)
for i in range(K):
    for j in range(K):
        ax.text(j, i, f"{pc[i, j] * 100:.1f}" if i == j else f"{pc[i, j] * 100:.0f}", ha="center", va="center", fontsize=9, color="white" if pc[i, j] > 0.5 else "black")
ax.set(xticks=range(K), yticks=range(K), xticklabels=NAMES, yticklabels=NAMES, xlabel="predicted", ylabel="true")
ax.set_title(f"{a.run}\n{a.split} set, % of each true class (n = {len(y)})", fontsize=10)
plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
fig.tight_layout()
fig.savefig(FIG / f"confusion_{a.run}_{a.split}.png")
plt.close(fig)

wrong = np.where(p != y)[0]
wrong = wrong[np.argsort(-conf[wrong])][:24]  # the most confident mistakes
fig, axs = plt.subplots(4, 6, figsize=(12, 8.6), dpi=120)
for ax, i in zip(axs.ravel(), list(wrong) + [None] * 24):
    ax.axis("off")
    if i is None:
        continue
    ax.imshow(X[i].permute(1, 2, 0).numpy())
    ax.set_title(f"true {NAMES[y[i]]}\npred {NAMES[p[i]]} ({conf[i] * 100:.0f}%)", fontsize=8)
fig.suptitle(f"{a.run}: most confident mistakes on the {a.split} set ({len(np.where(p != y)[0])} wrong of {len(y)})")
fig.tight_layout()
fig.savefig(FIG / f"mistakes_{a.run}_{a.split}.png")
plt.close(fig)
print(json.dumps({k: metrics[k] for k in ("split", "n", "acc", "macro_f1", "speed", "params")}))
print("recall:", {c: metrics["per_class"][c]["recall"] for c in CLASSES})
