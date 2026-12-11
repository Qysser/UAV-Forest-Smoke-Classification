# Historical experiments and training methodology

A **false alarm** means the model reported smoke in a smoke-free photo. A **miss** means a photo contained smoke and the model reported none. Accuracy is the percentage of all test photos classified correctly.

The [personal-photo experiment](personal_photos/README.md) starts all four variants from the Local-Image Adapted Classifier (M07) and uses the owner's new train and test folders. The following tables preserve the results of the earlier experiments.

## 1. Class weights on a new forest site

- All three versions used the same 3,817 Boreal training photos (3,598 smoke, 219 smoke-free). The visual features stayed fixed. Only the two-class output layer was trained.
- There were about 16.43 smoke photos per smoke-free photo. The weighted version used that ratio to give smoke-free examples more influence during training.
- The same 1,132 photos from Karkkila were reserved for testing. Only 37 were smoke-free, so the false-alarm count matters even when overall accuracy is high.

| Smoke-free weight | False alarms / 37 | Misses / 1,095 | Correct / 1,132 | Accuracy |
|---|---:|---:|---:|---:|
| Equal · 1 | 28 | 1 | 1,103 | 97.44% |
| Weighted · 16.43 | **15** | 2 | **1,115** | **98.50%** |
| Double · 32.86 | 26 | 3 | 1,103 | 97.44% |

[Recorded results for all three weights](evidence/boreal/results.csv) · [Predictions for equal and weighted](evidence/boreal/predictions.csv) · [Training and test split](evidence/boreal/image_split.csv)

## 2. Historical comparison of training sources

Each row uses the same 4,306 D-Fire test photos. The Pyro-only and joint models both started from the weighted Boreal model. Further training updated the last two feature blocks and the output layer.

| Model | Training for this version | False alarms / 2,225 | Misses / 2,081 | Correct / 4,306 | Accuracy |
|---|---|---:|---:|---:|---:|
| 20-Image Boreal Baseline (M01) | 20 Boreal photos | 1,925 | 114 | 2,267 | 52.65% |
| Boreal Equal-Weight Classifier (M02) | 3,817 Boreal photos | 2,048 | **55** | 2,203 | 51.16% |
| Boreal Imbalance-Weighted Classifier (M03) | Same photos, weight 16.43 | 1,759 | 201 | 2,346 | 54.48% |
| Boreal Double-Weight Classifier (M04) | Same photos, weight 32.86 | 1,836 | 167 | 2,303 | 53.48% |
| Pyro-SDIS Fine-Tuned Classifier (M05) | 11,249 Pyro-SDIS training photos | 571 | 1,366 | 2,369 | 55.02% |
| Multi-Source Fine-Tuned Classifier (M06) | Pyro-SDIS + D-Fire training photos | **152** | 489 | **3,665** | **85.11%** |

- The joint model gave **1,607 fewer false alarms** and **288 more misses** than the weighted model. It missed 489 of 2,081 smoke photos (23.5%).
- Pyro-only and joint training used the same starting checkpoint and trainable layers. Adding D-Fire training images changed accuracy from **55.02% to 85.11%** on the shared D-Fire test. Training-set size, class weights and validation composition also varied. The comparison measures the combined training change.
- Joint training started with 11,249 Pyro-SDIS and 14,122 D-Fire candidate images before validation selection and duplicate removal. The saved results do not record the final training count.
- D-Fire test results had informed the follow-up experiments. The joint model used separate D-Fire training images. Testing on new flights would assess performance on the intended UAV.

[Per-image answers from all six models](evidence/dfire/predictions.csv)

## 3. Local-image adaptation (M07)

- Starting from the joint model, I trained for five more rounds on 18 smoke and 18 smoke-free photos. The app loads the resulting `smoke_new_photos.pt`.
- In that last stage, a class of size `n` received a loss weight of `36 / (2 × n)`. Both classes had 18 images, so the weights were **1 for smoke-free** and **1 for smoke**.
- On 24 separate local photos, both versions got **21/24 (87.50%)** and made the same three mistakes: two false alarms and one miss.

[All 24 predictions before and after the update](evidence/local/predictions.csv)

## Code and data

- [Training and evaluation scripts](scripts/README.md)
- [Boreal Forest Fire](https://etsin.fairdata.fi/dataset/1dce1023-493a-4d63-a906-f2a44f831898) · [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis) · [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset)

## 4. Unified evaluation and ensemble experiments

[Latest experimental results](evidence/2026-12-11/README.md) · [Scientific model catalogue](model-catalogue.md) · [Architecture diagrams](../docs/architecture.md).
