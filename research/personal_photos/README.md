# Local-image class-weight adaptation experiment

**Question.** How does the importance assigned to each class during additional training affect false alarms and missed smoke on an owner's held-out photos?

All four copies start independently from [Local-Image Adapted Classifier (M07)](../../app/models/smoke_new_photos.pt). Its last training stage used 18 images per class. The class weight formula was `36 / (2 × 18) = 1` for each class. The experiment keeps the visual layers fixed and updates only the two-output layer with five full-batch Adam steps at a learning rate of 0.0001, as in that stage.

| Scientific model / saved variant | Smoke-free loss weight | Smoke loss weight |
|---|---:|---:|
| M08 — Local Equal-Weight Adaptation · `same_1_1.pt` | 1 | 1 |
| M09 — Local Smoke-Weighted Adaptation (2×) · `smoke_x2.pt` | 1 | 2 |
| M10 — Local Smoke-Free-Weighted Adaptation (2×) · `no_smoke_x2.pt` | 2 | 1 |
| M11 — Local Smoke-Weighted Adaptation (4×) · `smoke_x4.pt` | 1 | 4 |

### Prepare your photos

From the repository root in the Windows terminal, create the folders with the [app's Python environment](../../app/README.md).

```powershell
.\.venv\Scripts\python.exe research\personal_photos\run.py --init
```

| Put these photos here | Purpose |
|---|---|
| `data/personal/train/smoke/` | Training photos with visible smoke |
| `data/personal/train/no_smoke/` | Training photos without visible smoke |
| `data/personal/test/smoke/` | Held-out photos with visible smoke |
| `data/personal/test/no_smoke/` | Held-out photos without visible smoke |

Use your new collection in these folders. Reserve the test photos before training, including only images that the project models have never trained on and that you have never used to choose a model. Keep every video, burst or event entirely in one split. You can group related photos under the same source ID, for example `train/smoke/flight_07/` and `train/no_smoke/flight_07/`. The script checks source folders, file names such as `flight_07_frame12.jpg`, and SHA-256 file hashes across the splits. Keep crops and re-encoded copies together as well. Byte-identical duplicates within one split and label count once. The default photo folder and experiment outputs are ignored by Git.

### Run the comparison

```powershell
.\.venv\Scripts\python.exe research\personal_photos\run.py
```

The default evaluates **all** held-out images in one seeded random order. For a smaller random test, add `--test-per-class 20` to draw 20 photos of each class without replacement, assuming each folder contains at least 20. Both modes use one test list for every model. Use `--data "D:\ForestPhotos"` if the collection lives elsewhere. Choose the sample and weights before reviewing any test predictions.

### Which models are compared?

- **Local-Image Adapted Classifier (M07)** (`app_before`) and **20-Image Boreal Baseline (M01)** (`pilot_20`) are tested with their saved parameters.
- **Official MobileNetV3-Small** uses Torchvision's [ImageNet-1K weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html). Its original 1,000-class answer for every test image is recorded in `imagenet_raw_top1`. Its binary accuracy is undefined because its outputs use ImageNet labels. A separate reference, `imagenet_with_new_head`, fits a fresh two-class head on the personal training set with equal weights and the same five-step budget. The official weights download on the first run. If that download is unavailable, the summary covers the project models and the console identifies the missing reference.
- **Four local class-weight adaptations (M08–M11)** use the class weights in the table above. Comparing `app_before` with `same_1_1` measures what additional training on the new photos changed. Comparing the four continued models isolates the class-weight setting under this protocol.

### Read your results

Open the `research/runs/personal_...` directory printed by the program. Each run has its own directory.

| File | What to look for |
|---|---|
| `comparison.csv` | Correct count, ordinary accuracy, false alarms, missed smoke and rank. Balanced accuracy gives equal importance to the percentage correct in each class. Tied scores share the same rank. |
| `predictions.csv` | One row per test photo with its true label and each model's answer. |
| `mistakes.csv` | The file name and type of every binary classification error, grouped by model. |
| `manifest.csv` | The training photos and exact test draw, with their labels, source IDs when available, and SHA-256 hashes. |
| `settings.json` | Counts, class weights, training settings, seed, software versions and checkpoint hashes. |
| Four `.pt` files | The four trained variants. The desktop app continues to load its existing checkpoint. |

Interpret the ranking on this particular test set. Use a fresh set of flights or events to confirm a model chosen after seeing these scores.

[Model catalogue](../model-catalogue.md) · [Unified results](../evidence/2026-12-11/README.md)
