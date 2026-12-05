# Vehicle type recognition for NJIT parking entrances

ECE 488 (Applied AI Algorithms and Systems, NJIT) course project.

Part of the Octopark smart-parking idea ([NJITSMARTCAMPUS](https://github.com/anxious956/NJITSMARTCAMPUS)). A teammate works on license plates; this project recognizes **what kind of vehicle** is entering a lot, so the system can route it, for example motorcycles to motorcycle spaces and large trucks away from decks with a height limit.

## The three questions the presentation must answer

1. **Problem:** classify a vehicle seen by an entrance camera into one of the classes below.
2. **Model architecture:** a small CNN baseline, then ResNet-18 transfer learning, then MobileNetV3 for edge speed.
3. **Results:** tools and environment, and the effect of each tuning change.

## Classes

| Project class | MIO-TCD source classes | Labeled images available |
|---|---|---|
| Car | car | 260,518 |
| Pickup truck | pickup_truck | 50,906 |
| Van | work_van | 9,679 |
| Large truck | single_unit_truck + articulated_truck | 15,466 |
| Bus | bus | 10,316 |
| Motorcycle | motorcycle | 1,982 |

MIO-TCD's bicycle, pedestrian, non-motorized_vehicle and background classes are left out. [LOG.md](LOG.md) records every decision.

## Data

| Source | What | Where it lives |
|---|---|---|
| [MIO-TCD classification set](https://tcd.miovision.com/challenge/dataset.html) | 648,959 labeled vehicle crops from traffic cameras in Canada and the US, 11 classes | local only: `C:\Users\doruk\datasets\mio-tcd` |
| Our own NJIT photos (planned) | phone video at lot entrances, cropped per vehicle | local only, never committed |

Datasets are not stored in this repo: they are large, and MIO-TCD's license (CC BY-NC-SA 4.0) allows non-commercial use with attribution. Please cite:

> Z. Luo et al., "MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization," *IEEE Transactions on Image Processing*, 2018.

**Privacy:** NJIT photos stay on the laptop. Plates and faces are blurred in anything shown in slides.

## Environment

- Laptop: RTX 4070 Laptop GPU (8 GB), i9-14900HX, 32 GB RAM, Windows 11
- Python 3.14 in a virtual environment at `C:\Users\doruk\.venvs\ece488`
- PyTorch 2.14.1 + torchvision 0.29.1, CUDA 13.0 build

Install:

```
python -m venv C:\Users\doruk\.venvs\ece488
C:\Users\doruk\.venvs\ece488\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
C:\Users\doruk\.venvs\ece488\Scripts\python -m pip install -r requirements.txt
```

## Results so far

Final model: **ResNet-18, ImageNet-pretrained, fine-tuned** (SGD lr 0.01, weight decay 5e-3, cosine schedule, 15 epochs, 128×128).

| | Accuracy | Macro-F1 |
|---|---|---|
| Baseline small CNN (validation) | 0.898 | 0.908 |
| **Final model, test set (mean of 3 seeds)** | **0.947 ± 0.002** | **0.953 ± 0.002** |

30 runs in total: 5 architecture runs, 17 one-change tuning runs, 4 combination runs and 4 seed repeats. Every run, number and decision is in [LOG.md](LOG.md); per-run logs are in `results/`, figures in `results/figures/`.

## Presentation

`presentation/index.html` (open in a browser); `presentation/vehicle-type-recognition-slides.pptx`, native PowerPoint with editable text, entrance animations and speaker notes (rebuilt by `python src/export_pptx.py`, needs PowerPoint); `presentation/vehicle-type-recognition-slides.pdf`, static (rebuilt by `python src/export_slides.py`).

## How to reproduce

```
python src/prepare_data.py --cap 12000          # splits (seed 488)
python src/build_cache.py --size 128            # 128x128 cache
python src/train.py --name final --model resnet18 --pretrained --opt sgd --lr 0.01 --wd 5e-3 --epochs 15
python src/evaluate.py --run final --split test
python src/plots.py
```
