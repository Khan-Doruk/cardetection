# Work log

Newest entries at the bottom. Each entry: what was done, what was decided, and why.

## 2026-12-03 — Setup and dataset

- **Project chosen:** vehicle type recognition at NJIT parking entrances, as part of the Octopark idea. A teammate covers license plates.
- **GPU environment:** the laptop's existing PyTorch was a CPU-only build (2.10.0+cpu). Installed PyTorch 2.14.1 + torchvision 0.29.1 (CUDA 13.0) in a separate virtual environment, outside OneDrive so its 3.1 GB does not sync. Check passed: `torch.cuda.is_available()` is True on the RTX 4070 Laptop GPU (8.6 GB).
- **Dataset chosen: MIO-TCD classification set.** Searched for large vehicle-type datasets. MIO-TCD matches our classes almost exactly (car, pickup truck, work van, single-unit truck, articulated truck, bus, motorcycle, bicycle) and comes from fixed traffic cameras, which resemble an entrance camera. The official download still works (checked 2026-12-03): `MIO-TCD-Classification.tar`, 3,117,240,320 bytes. License CC BY-NC-SA 4.0.
  - Considered and not used for now: Hugging Face had no image dataset with these body types; Stanford Cars labels make and model, not body type; Open Images V7 has Car/Truck/Van/Bus/Motorcycle and stays an option if NJIT photos show a gap between traffic-camera and phone images.
- **Data location:** `C:\Users\doruk\datasets\mio-tcd`, outside the repo and outside OneDrive.
- **Download done:** 3,117,240,320 bytes in 119 s, size matches the server. The archive has `train/<class>/` (519,164 labeled images), `test/` (129,795 challenge images with no public labels, not used) and `gt_train.csv`.
- **Class counts** (from `gt_train.csv`): car 260,518 · background 160,000 · pickup_truck 50,906 · articulated_truck 10,346 · bus 10,316 · work_van 9,679 · pedestrian 6,262 · single_unit_truck 5,120 · bicycle 2,284 · motorcycle 1,982 · non-motorized_vehicle 1,751.
- **Final classes (6):** Car, Pickup truck, Van (= work_van), Large truck (= single_unit + articulated), Bus, Motorcycle. Bicycle was dropped to match the project's class list.
- **Imbalance:** motorcycle has 1,982 images vs 260,518 cars. Plan: cap large classes when building splits, then compare class-weighted loss vs oversampling as a tuning experiment.
- **To check:** the dataset README does not define its classes; look at samples to see whether passenger minivans and SUVs are labeled car.

## 2026-12-04 — Splits, pipeline, baseline

- **Extraction verified:** every image listed in `gt_train.csv` for the six classes is on disk.
- **Splits** (`src/prepare_data.py --cap 12000`, seed 488): each class capped at 12,000, then split 80/10/10. Train 46,385 · val 5,796 · test 5,796. Per class (train/val/test): car 9600/1200/1200 · pickup 9600/1200/1200 · van 7745/967/967 · large truck 9600/1200/1200 · bus 8254/1031/1031 · motorcycle 1586/198/198.
- **Image sizes** (2,000 sampled): median 144×102 px (10th–90th percentile: 74–357 wide, 53–247 high). Training size chosen: 128×128, padded to square first so long buses and trucks are not cut off (`src/build_cache.py`, 18 s for all 58k images).
- **Sample check:** images are low-resolution traffic-camera crops. Passenger minivans appear under both car and work_van, so some car↔van confusion is label noise in the dataset, not only model error.
- **Training script** `src/train.py`: small CNN / ResNet-18 / MobileNetV3; options for pretrained, frozen backbone, optimizer, learning rate, weight decay, cosine schedule, augmentation (flip, shift/scale, brightness/contrast on the GPU), class balancing, dropout, input size. Mixed precision (bf16). Reports validation only; the test set is used once for final models (`--test`), as the L5 slides recommend.
- **A1 baseline, small CNN** (4 conv-ReLU-pool blocks + 2 FC layers, 2.34M parameters, Adam lr 1e-3, cosine, augmentation on, 15 epochs): **val accuracy 0.898, macro-F1 0.908**, motorcycle recall 0.944, best epoch 12, 10 s/epoch, 2.6 min. From epoch ~10 training accuracy keeps rising (0.96) while validation stays ~0.90: the start of overfitting, so regularization is worth tuning.
- **Started:** architecture comparison A2–A5 (ResNet-18 from scratch, pretrained fine-tuned, pretrained frozen, MobileNetV3 pretrained).

## 2026-12-04 — Architecture comparison (A1–A5)

All runs: 15 epochs, batch 128, cosine schedule with 1-epoch warmup, augmentation on, 128×128 input, single seed, validation set of 5,796 images.

| Run | Model | Params | Setup | Val acc | Val macro-F1 | Motorcycle recall | Min |
|---|---|---|---|---|---|---|---|
| A1 | Small CNN | 2.34M | Adam 1e-3 | 0.898 | 0.908 | 0.944 | 2.6 |
| A2 | ResNet-18, from scratch | 11.18M | SGD 0.05, wd 5e-4 | 0.915 | 0.921 | 0.949 | 3.4 |
| A3 | ResNet-18, ImageNet, fine-tune all | 11.18M | SGD 0.01, wd 5e-4 | 0.932 | 0.941 | 0.990 | 3.5 |
| A4 | ResNet-18, ImageNet, frozen (last layer only) | 3,078 trainable | Adam 1e-3 | 0.638 | 0.660 | 0.753 | 1.5 |
| A5 | MobileNetV3-Large, ImageNet, fine-tune all | 4.21M | AdamW 1e-3, wd 1e-4 | 0.941 | 0.948 | 0.990 | 8.1 |

- Pretraining helps: A3 beats A2 by ~1.8 points (note A2 used the higher learning rate usual for training from scratch, so settings differ).
- Frozen ImageNet features fail on low-resolution traffic-camera crops (A4, 0.64): matches the L5 transfer-learning table, "very different dataset → fine-tune all layers".
- MobileNetV3 is best and the natural choice for an edge device, but trains slower per epoch on this GPU (~30 s vs 13 s) because its depthwise convolutions are inefficient on GPUs.
- Single seed; differences below ~1 point (A3 vs A5) may be noise.
- A3 and A5 reach 99%+ training accuracy vs 93–94% validation: overfitting, so regularization is part of the tuning round.
- **Next:** tuning round B on pretrained ResNet-18 (fastest good model), changing one setting at a time from the A3 setup.

## 2026-12-04 — Tuning round B (one change at a time from A3)

Base: ResNet-18, ImageNet weights, fine-tune all, SGD lr 0.01, weight decay 5e-4, cosine, batch 128, augmentation on, 128×128, 15 epochs (A3: val macro-F1 0.941). Each run changes one setting. Single seed, so differences under ~0.01 may be noise.

| Run | Change | Val acc | Val macro-F1 | vs A3 | Car recall | Van recall | Motorcycle recall | Train–val gap |
|---|---|---|---|---|---|---|---|---|
| B01 | lr 0.001 | 0.902 | 0.910 | −0.031 | 0.850 | 0.859 | 0.960 | 0.044 |
| B02 | lr 0.003 | 0.922 | 0.930 | −0.011 | 0.874 | 0.886 | 0.985 | 0.061 |
| B03 | **lr 0.03** | 0.941 | **0.948** | **+0.007** | 0.910 | 0.929 | 0.980 | 0.052 |
| B04 | Adam lr 1e-4 | 0.931 | 0.939 | −0.002 | 0.897 | 0.899 | 0.985 | 0.064 |
| B05 | AdamW lr 1e-4, wd 0.05 | 0.931 | 0.939 | −0.001 | 0.900 | 0.896 | 0.985 | 0.064 |
| B06 | no LR schedule | 0.921 | 0.930 | −0.011 | 0.887 | 0.880 | 0.980 | 0.051 |
| B07 | dropout 0.3 | 0.935 | 0.943 | +0.002 | 0.907 | 0.906 | 0.985 | 0.055 |
| B08 | dropout 0.5 | 0.935 | 0.941 | +0.001 | 0.900 | 0.910 | 0.985 | 0.054 |
| B09 | weight decay 0 | 0.933 | 0.940 | −0.000 | 0.896 | 0.912 | 0.980 | 0.059 |
| B10 | **weight decay 5e-3** | 0.945 | **0.951** | **+0.010** | 0.918 | 0.927 | 0.985 | 0.046 |
| B11 | no augmentation | 0.934 | 0.942 | +0.001 | 0.910 | 0.917 | 0.975 | 0.068 |
| B12 | class-weighted loss | 0.936 | 0.943 | +0.003 | 0.902 | 0.914 | 0.990 | 0.056 |
| B13 | oversampling | 0.933 | 0.941 | +0.000 | 0.897 | 0.910 | 0.990 | 0.058 |
| B14 | batch 64 | 0.940 | 0.947 | +0.006 | 0.922 | 0.915 | 0.990 | 0.052 |
| B15 | batch 256 | 0.928 | 0.936 | −0.005 | 0.869 | 0.901 | 0.980 | 0.064 |
| B16 | input 64×64 | 0.923 | 0.931 | −0.010 | 0.877 | 0.892 | 0.960 | 0.063 |
| B17 | input 96×96 | 0.930 | 0.937 | −0.004 | 0.897 | 0.906 | 0.975 | 0.062 |

Findings:
- **Helped:** stronger weight decay (+0.010, and the smallest train–val gap of the good runs), higher learning rate 0.03 (+0.007), batch 64 (+0.006; with the same lr this also means more, noisier updates per epoch).
- **Hurt:** learning rate too low (−0.031, still improving at epoch 15), no LR schedule (−0.011), smaller inputs (64: −0.010, 96: −0.004), batch 256 (−0.005).
- **No clear effect (within noise):** dropout, Adam/AdamW vs SGD, class balancing, augmentation. Augmentation did not raise validation scores but did shrink the train–val gap slightly (0.061 vs 0.068).
- **Class imbalance turned out not to matter:** motorcycle recall is 0.96–0.99 in every run, with or without balancing. Motorcycles look very different from the other classes.
- **Remaining errors** are mostly car ↔ pickup and van → car, partly label noise (minivans appear in both car and work_van).
- **Next:** combine the winners (lr 0.03 + weight decay 5e-3, ± batch 64), train longer, apply the same idea to MobileNetV3, then repeat the final candidates with different seeds before using the test set once.

## 2026-12-04 — Round C: combining the winners

| Run | Settings | Val acc | Val macro-F1 | Train–val gap | Min |
|---|---|---|---|---|---|
| C1 | ResNet-18, SGD lr 0.03 + wd 5e-3 | 0.934 | 0.941 | 0.041 | 3.7 |
| C2 | C1 + batch 64 | 0.925 | 0.933 | 0.034 | 6.0 |
| C3 | C1, 30 epochs | 0.936 | 0.942 | 0.051 | 7.3 |
| C4 | MobileNetV3, AdamW lr 1e-3, wd 0.05 | 0.943 | 0.950 | 0.055 | 10.2 |

- **Combining lr 0.03 and wd 5e-3 made it worse** (0.941 vs 0.948 and 0.951 alone). With SGD the per-step weight shrinkage is lr × wd: A3 5e-6, B03 1.5e-5, B10 5e-5, C1 1.5e-4. Both winners raised the same product, and combining them over-regularizes: the train–val gap shrinks but validation drops. Batch 64 (more steps) pushes further the same way (C2, 0.933).
- Training 30 epochs instead of 15 did not help (C3).
- Stronger weight decay for MobileNetV3: 0.950 vs 0.948 (within noise).
- **Final candidates:** B10 (ResNet-18, SGD lr 0.01, wd 5e-3) and C4 (MobileNetV3, AdamW lr 1e-3, wd 0.05). Next: 2 more seeds each, choose by mean validation macro-F1, then evaluate the chosen model on the test set once.

## 2026-12-04 — Seeds, final choice, test set

**Seed repeats** (same settings, seeds 0/1/2; validation macro-F1):

| Setup | Seed 0 | Seed 1 | Seed 2 | Mean ± sd |
|---|---|---|---|---|
| ResNet-18, SGD lr 0.01, wd 5e-3 (B10 / D_r18) | 0.951 | 0.948 | 0.951 | **0.950 ± 0.001** |
| MobileNetV3, AdamW lr 1e-3, wd 0.05 (C4 / D_mnv3) | 0.950 | 0.950 | 0.946 | 0.949 ± 0.003 |

The two are tied (difference smaller than the seed spread). **Final model: ResNet-18**: slightly higher, more consistent across seeds, 2.5× faster to train. Chosen on validation only, before looking at the test set.

**Inference speed** (`src/evaluate.py`, GPU idle, bf16 on GPU, fp32 on CPU, 128×128 input):

| Model | Params | GPU, 1 image | GPU, batch 64 | CPU (i9-14900HX), 1 image |
|---|---|---|---|---|
| Small CNN | 2.34M | 1.1 ms | 16,465 img/s | 3.5 ms |
| ResNet-18 | 11.18M | 3.5 ms | 15,887 img/s | 8.2 ms |
| MobileNetV3 | 4.21M | 8.4 ms | 8,035 img/s | 12.5 ms |

MobileNetV3 has the fewest parameters of the two good models but is slower on this laptop (depthwise convolutions run inefficiently on desktop GPUs and CPUs); on an edge accelerator this could differ and was not measured. All three are far faster than a gate camera needs.

**Test set, used once, final model with all 3 seeds** (5,796 images):

| Seed | Test acc | Test macro-F1 |
|---|---|---|
| 0 (B10) | 0.9453 | 0.9512 |
| 1 | 0.9467 | 0.9522 |
| 2 | 0.9493 | 0.9549 |
| **Mean ± sd** | **0.947 ± 0.002** | **0.953 ± 0.002** |

Per class (mean of 3 seeds): car recall 0.925 / precision 0.914 · pickup 0.946 / 0.924 · van 0.907 / 0.945 · large truck 0.970 / 0.970 · bus 0.978 / 0.982 · motorcycle 0.981 / 0.993.

Test matches validation (0.950), so the tuning did not overfit the validation set. Weakest class: van (recall 0.91), mostly confused with car, partly because passenger minivans are labeled both ways in MIO-TCD.

**Next:** test on our own NJIT photos (domain shift: phone photos vs traffic cameras), then the slides.

## 2026-12-04 — Presentation

12-slide deck for the 10-minute talk in `presentation/`: open `index.html` in a browser (arrow keys or click to move, N for speaker notes, E to edit text, Ctrl+S to save edits, F for full screen). `vehicle-type-recognition-slides.pdf` is the same deck printed for Canvas.

- Slides 2–4 answer Q1 (problem, task, data), 5–6 answer Q2 (three architectures, ResNet-18), 7–11 answer Q3 (tools, architecture comparison, 17 one-change runs, test results, errors), 12 sums up.
- Charts are drawn in HTML from the numbers above, not pasted figures.
- `src/slide_assets.py` exports the vehicle crops shown on slides 3 and 11: clear validation examples per class (random picks from the final model's 300 most confident correct answers), and the model's most confident test mistakes (seed-1 run).
- PDF: `python src/export_slides.py` (headless Chrome, static).
- PowerPoint: `python src/export_pptx.py`. Headless Chrome lays out `index.html` and dumps every box, text run and animation; python-pptx rebuilds each slide from native shapes, text boxes and pictures; PowerPoint (COM) adds the entrance animations with the same order and delays as the HTML (all automatic, With Previous) and fade transitions. Text is editable, speaker notes included.
  - Font: Bahnschrift / Bahnschrift Condensed, which ships with Windows (Barlow would need installing). Chrome ignores the width axis of the installed Bahnschrift, so the layout pass loads the font file as a web font and sets the axes directly; kerning off, as in PowerPoint (widths then agree within 1%).
  - PowerPoint places the first baseline at 0.75 x the exact line spacing, CSS centres the line; text boxes are positioned from Chrome's measured baseline.
- Content: removed the teammate/Octopark framing and the next-steps list; this deck is for the course only. Slide 16 is now just the three answers.
- Shortened 16 → 11 slides: dropped preparation, baseline layers, combination lesson, seeds/speed and errors. Their key points moved to the data slide (cap, split), the architecture slide footer (ResNet-18 vs MobileNetV3 tie, 2.4× faster) and speaker notes.
- Then: errors slide back in (before the summary); ResNet/MobileNetV3 citations on the models slide; macro-F1 and F1 defined on the architecture slide; the tuning chart now explains its starting point, axis and columns.
