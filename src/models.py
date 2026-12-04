"""Model definitions shared by evaluation (train.py keeps an identical copy for the runs already logged)."""
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class SmallCNN(nn.Module):
    """Baseline from Lecture 4: conv-ReLU-pool blocks, then fully connected layers."""

    def __init__(self, k, p):
        super().__init__()
        chans = [3, 32, 64, 128, 128]
        layers = []
        for a, b in zip(chans, chans[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(128 * 8 * 8, 256), nn.ReLU(inplace=True), nn.Dropout(p), nn.Linear(256, k))

    def forward(self, x):
        if x.shape[-1] != 128:
            x = F.interpolate(x, size=128, mode="bilinear", align_corners=False)
        return self.head(self.features(x))


def build_model(name, k, dropout=0.0):
    """Same architectures as train.py, without downloading ImageNet weights (a checkpoint is loaded after)."""
    if name == "smallcnn":
        return SmallCNN(k, dropout)
    if name == "resnet18":
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, k))
        return m
    m = torchvision.models.mobilenet_v3_large(weights=None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, k)
    if dropout:
        m.classifier[2].p = dropout
    return m
