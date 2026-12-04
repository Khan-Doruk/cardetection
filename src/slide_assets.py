"""Export small image crops for the presentation.

- presentation/assets/samples/<class>_<i>.png: clear validation examples per class
  (picked at random from the final model's 300 most confident correct predictions)
- presentation/assets/mistakes/m<i>.png: the final model's most confident test mistakes,
  with their labels printed as JSON

Usage: python src/slide_assets.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classes import CLASSES  # noqa: E402
from models import build_model  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "presentation" / "assets"
CACHE = "C:/Users/doruk/datasets/mio-tcd/cache_128"
RUN = "D_r18_wd5e-3_seed1"  # the median of the three final seeds on the test set

cfg = json.loads((REPO / "results" / RUN / "config.json").read_text())
dev = torch.device("cuda")
model = build_model(cfg["model"], len(CLASSES), cfg["dropout"])
model.load_state_dict(torch.load(REPO / "runs" / RUN / "best.pt", weights_only=True))
model = model.to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255


def predict(X):
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), 512):
            x = torch.from_numpy(X[i:i + 512]).permute(0, 3, 1, 2).to(dev).float()
            out.append(model((x - mean) / std).float().softmax(1).cpu())
    return torch.cat(out).numpy()


rng = np.random.default_rng(488)
(OUT / "samples").mkdir(parents=True, exist_ok=True)
(OUT / "mistakes").mkdir(parents=True, exist_ok=True)

d = np.load(f"{CACHE}/val.npz")
X, y = d["X"], d["y"]
p = predict(X)
pred, conf = p.argmax(1), p.max(1)
for k, c in enumerate(CLASSES):
    idx = np.where((y == k) & (pred == k))[0]
    top = idx[np.argsort(-conf[idx])][:300]
    for j, i in enumerate(rng.choice(top, 4, replace=False)):
        Image.fromarray(X[i]).save(OUT / "samples" / f"{c}_{j}.png")

d = np.load(f"{CACHE}/test.npz")
X, y = d["X"], d["y"]
p = predict(X)
pred, conf = p.argmax(1), p.max(1)
wrong = np.where(pred != y)[0]
wrong = wrong[np.argsort(-conf[wrong])][:12]
info = []
for j, i in enumerate(wrong):
    Image.fromarray(X[i]).save(OUT / "mistakes" / f"m{j}.png")
    info.append({"file": f"m{j}.png", "true": CLASSES[y[i]], "pred": CLASSES[pred[i]], "conf": round(float(conf[i]), 3)})
print(json.dumps(info))
print("test wrong:", int((pred != y).sum()), "of", len(y))
