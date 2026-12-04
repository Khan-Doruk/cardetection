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
