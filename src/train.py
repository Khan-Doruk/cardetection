"""Train one vehicle-type classifier and log everything.

Examples:
    python src/train.py --name baseline --model smallcnn --opt adam --lr 1e-3 --epochs 15
    python src/train.py --name r18_ft --model resnet18 --pretrained --opt sgd --lr 0.01 --epochs 15
    python src/train.py --name r18_ft_final --model resnet18 --pretrained --test   # touch the test set only for final models

Outputs:
    results/<name>/config.json, log.csv (per epoch), metrics.json   -> committed to git
    results/summary.csv (one row per run)                           -> committed to git
    runs/<name>/best.pt (best checkpoint by val macro-F1)          -> local only
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from classes import CLASSES

REPO = Path(__file__).resolve().parent.parent
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", choices=["smallcnn", "resnet18", "mobilenetv3"], default="smallcnn")
ap.add_argument("--pretrained", action="store_true", help="start from ImageNet weights")
ap.add_argument("--freeze", action="store_true", help="train only the last layer (linear probe)")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--opt", choices=["sgd", "adam", "adamw"], default="adam")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=0.0, help="weight decay")
ap.add_argument("--sched", choices=["cosine", "none"], default="cosine")
ap.add_argument("--aug", choices=["none", "basic"], default="basic", help="basic = flip + shift/scale + brightness/contrast")
ap.add_argument("--balance", choices=["none", "weighted", "oversample"], default="none")
ap.add_argument("--dropout", type=float, default=0.0)
ap.add_argument("--size", type=int, default=128, help="input size; the 128 cache is resized on the GPU")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--test", action="store_true", help="also evaluate the test set (final models only)")
ap.add_argument("--cache", default="C:/Users/doruk/datasets/mio-tcd/cache_128")
args = ap.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True


def load(split):
    d = np.load(f"{args.cache}/{split}.npz")
    return torch.from_numpy(d["X"]).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(d["y"])


Xtr, ytr = load("train")
Xva, yva = load("val")
K = len(CLASSES)
counts = torch.bincount(ytr, minlength=K).float()


# ---------------- models ----------------
class SmallCNN(nn.Module):
    """Baseline from Lecture 4: conv-ReLU-pool blocks, then fully connected layers."""

    def __init__(self, k, p):
        super().__init__()
        chans = [3, 32, 64, 128, 128]
        layers = []
        for a, b in zip(chans, chans[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)  # 128 -> 64 -> 32 -> 16 -> 8
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(128 * 8 * 8, 256), nn.ReLU(inplace=True), nn.Dropout(p), nn.Linear(256, k))

    def forward(self, x):
        if x.shape[-1] != 128:
            x = F.interpolate(x, size=128, mode="bilinear", align_corners=False)
        return self.head(self.features(x))


def build():
    if args.model == "smallcnn":
        return SmallCNN(K, args.dropout), None
    if args.model == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if args.pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(args.dropout), nn.Linear(m.fc.in_features, K))
        return m, m.fc
    m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V2" if args.pretrained else None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, K)
    if args.dropout:
        m.classifier[2].p = args.dropout
    return m, m.classifier


model, head = build()
if args.freeze:
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True
model = model.to(dev).to(memory_format=torch.channels_last)
n_params = sum(p.numel() for p in model.parameters())
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

params = [p for p in model.parameters() if p.requires_grad]
if args.opt == "sgd":
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.wd)
elif args.opt == "adam":
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.wd)
else:
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
steps_per_epoch = math.ceil(len(ytr) / args.bs)
total = steps_per_epoch * args.epochs
warm = min(steps_per_epoch, total // 10)
lr_at = lambda s: (s + 1) / warm if s < warm else (0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) if args.sched == "cosine" else 1.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

cls_w = (counts.sum() / (K * counts)).to(dev) if args.balance == "weighted" else None
crit = nn.CrossEntropyLoss(weight=cls_w)
mean, std = MEAN.to(dev), STD.to(dev)


def augment(x):
    """GPU augmentation (L5 p.40-43): random flip, small shift/scale, brightness and contrast jitter."""
    n = x.shape[0]
    s = torch.empty(n, device=dev).uniform_(0.85, 1.0)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    tx, ty = (torch.rand(2, n, device=dev) - 0.5) * 0.16
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = s * flip, s, tx, ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    b = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    c = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * c + m) * b


def prep(xb, train):
    x = xb.to(dev, non_blocking=True).float()
    if train and args.aug == "basic":
        x = augment(x)
    if args.size != 128:
        x = F.interpolate(x, size=args.size, mode="bilinear", align_corners=False)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def evaluate(X, y):
    model.eval()
    preds, loss = [], 0.0
    for i in range(0, len(y), 512):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(prep(X[i:i + 512], False))
        loss += F.cross_entropy(out.float(), y[i:i + 512].to(dev), reduction="sum").item()
        preds.append(out.argmax(1).cpu())
    p = torch.cat(preds).numpy()
    t = y.numpy()
    return loss / len(t), (p == t).mean(), f1_score(t, p, average="macro"), p


out_dir = REPO / "results" / args.name
ck_dir = REPO / "runs" / args.name
out_dir.mkdir(parents=True, exist_ok=True)
ck_dir.mkdir(parents=True, exist_ok=True)
cfg = vars(args) | {"params_total": n_params, "params_trainable": n_train, "train_size": len(ytr), "val_size": len(yva),
                    "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
(out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
print(f"{args.name}: {args.model}, {n_params:,} params ({n_train:,} trainable), {len(ytr)} train / {len(yva)} val", flush=True)

log = open(out_dir / "log.csv", "w", newline="")
w = csv.writer(log)
w.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "seconds"])
best_f1, best_ep = -1, 0
if args.balance == "oversample":
    sample_p = (1.0 / counts)[ytr]
    sample_p /= sample_p.sum()
t_start = time.time()
for ep in range(1, args.epochs + 1):
    model.train()
    t0 = time.time()
    idx = torch.multinomial(sample_p, len(ytr), replacement=True) if args.balance == "oversample" else torch.randperm(len(ytr))
    tl, tc, tn = 0.0, 0, 0
    for i in range(0, len(idx), args.bs):
        b = idx[i:i + args.bs]
        xb, yb = prep(Xtr[b].pin_memory(), True), ytr[b].to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb)
            loss = crit(out.float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tl += loss.item() * len(b)
        tc += (out.argmax(1) == yb).sum().item()
        tn += len(b)
    vl, va, vf, _ = evaluate(Xva, yva)
    dt = time.time() - t0
    w.writerow([ep, f"{opt.param_groups[0]['lr']:.6g}", f"{tl / tn:.4f}", f"{tc / tn:.4f}", f"{vl:.4f}", f"{va:.4f}", f"{vf:.4f}", f"{dt:.1f}"])
    log.flush()
    print(f"epoch {ep:2d}/{args.epochs}  train loss {tl / tn:.3f} acc {tc / tn:.3f} | val loss {vl:.3f} acc {va:.3f} macroF1 {vf:.3f} | {dt:.1f}s", flush=True)
    if vf > best_f1:
        best_f1, best_ep = vf, ep
        torch.save(model.state_dict(), ck_dir / "best.pt")
log.close()

model.load_state_dict(torch.load(ck_dir / "best.pt", weights_only=True))
vl, va, vf, vp = evaluate(Xva, yva)
pr, rc, f1s, _ = precision_recall_fscore_support(yva.numpy(), vp, labels=range(K), zero_division=0)
metrics = {"best_epoch": best_ep, "val_acc": round(float(va), 4), "val_macro_f1": round(float(vf), 4),
           "val_per_class": {c: {"precision": round(float(pr[i]), 4), "recall": round(float(rc[i]), 4), "f1": round(float(f1s[i]), 4)} for i, c in enumerate(CLASSES)},
           "val_confusion": confusion_matrix(yva.numpy(), vp, labels=range(K)).tolist(), "train_minutes": round((time.time() - t_start) / 60, 2)}
if args.test:
    Xte, yte = load("test")
    tl_, ta, tf, tp = evaluate(Xte, yte)
    metrics |= {"test_acc": round(float(ta), 4), "test_macro_f1": round(float(tf), 4), "test_confusion": confusion_matrix(yte.numpy(), tp, labels=range(K)).tolist()}
(out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

summary = REPO / "results" / "summary.csv"
new = not summary.exists()
with open(summary, "a", newline="") as fh:
    sw = csv.writer(fh)
    if new:
        sw.writerow(["name", "model", "pretrained", "freeze", "opt", "lr", "wd", "sched", "aug", "balance", "dropout", "size", "bs", "epochs",
                     "best_epoch", "val_acc", "val_macro_f1", "motorcycle_recall", "minutes", "test_acc", "test_macro_f1"])
    sw.writerow([args.name, args.model, args.pretrained, args.freeze, args.opt, args.lr, args.wd, args.sched, args.aug, args.balance, args.dropout,
                 args.size, args.bs, args.epochs, best_ep, metrics["val_acc"], metrics["val_macro_f1"], metrics["val_per_class"]["motorcycle"]["recall"],
                 metrics["train_minutes"], metrics.get("test_acc", ""), metrics.get("test_macro_f1", "")])
print(f"done: best epoch {best_ep}, val acc {va:.4f}, val macro-F1 {vf:.4f}, motorcycle recall {rc[CLASSES.index('motorcycle')]:.3f}, {metrics['train_minutes']} min", flush=True)
