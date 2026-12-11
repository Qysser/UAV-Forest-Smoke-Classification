# Model catalogue and reproducibility identifiers

All fifteen trained binary classifiers use MobileNetV3-Small. Display names describe the training method, not the application that happens to load the model. The M-identifiers below are documentation identifiers; existing checkpoint filenames and CSV keys are unchanged to preserve reproducibility.

## Individual classifiers

| ID | Scientific display name | Training description | Original alias / file or evidence ID |
|---|---|---|---|
| M01 | **20-Image Boreal Baseline** | Frozen pretrained features; binary head trained on 20 labelled Boreal images. | Pilot · `smoke_pilot_model.pt` |
| M02 | **Boreal Equal-Weight Classifier** | Boreal training; equal loss weights. | Equal · `smoke_equal.pt` |
| M03 | **Boreal Imbalance-Weighted Classifier** | Boreal training; smoke-free class loss weight 16.43. | Weighted · `smoke_weighted.pt` |
| M04 | **Boreal Double-Weight Classifier** | Boreal training; smoke-free class loss weight 32.86. | Double · `smoke_double_weight.pt` |
| M05 | **Pyro-SDIS Fine-Tuned Classifier** | Further training from M03 on Pyro-SDIS; partial feature fine-tuning. | Pyro · `smoke_pyro_finetuned.pt` |
| M06 | **Multi-Source Fine-Tuned Classifier** | Further training from M03 on Pyro-SDIS and D-Fire; partial feature fine-tuning. | Joint · `smoke_joint_finetuned.pt` |
| M07 | **Local-Image Adapted Classifier** | M06 adapted using 18 smoke and 18 smoke-free images. | App / App Before · `smoke_new_photos.pt` |
| M08 | **Local Equal-Weight Adaptation** | M07 further trained on the same personal training set as M09–M11; class weights 1:1. | Same 1:1 · `same_1_1.pt` |
| M09 | **Local Smoke-Weighted Adaptation (2×)** | M07 adapted with smoke loss weight 2, smoke-free weight 1. | Smoke ×2 · `smoke_x2.pt` |
| M10 | **Local Smoke-Free-Weighted Adaptation (2×)** | M07 adapted with smoke-free loss weight 2, smoke weight 1. | No Smoke ×2 · `no_smoke_x2.pt` |
| M11 | **Local Smoke-Weighted Adaptation (4×)** | M07 adapted with smoke loss weight 4, smoke-free weight 1. | Smoke ×4 · `smoke_x4.pt` |
| M12 | **Partition-A Adapted Classifier** | Independent adaptation on training partition A (188 entries). | Model A · `model_A (original evidence ID)` |
| M13 | **Partition-B Adapted Classifier** | Independent adaptation on training partition B (209 entries). | Model B · `model_B (original evidence ID)` |
| M14 | **Partition-C Adapted Classifier** | Independent adaptation on training partition C (311 entries). | Model C · `model_C (original evidence ID)` |
| M15 | **Partition-D Adapted Classifier** | Independent adaptation on training partition D (199 entries). | Model D · `model_D (original evidence ID)` |

## Ensemble systems

| ID | Scientific display name | Components / decision method | Original alias |
|---|---|---|---|
| E01 | Four-Partition Majority-Voting Ensemble | M12–M15, hard voting; ties deferred | ABCD hard voting / vote |
| E02 | All-Classifier Equal-Weight Probability Ensemble | M01–M15, mean smoke score, threshold 0.50 | All15_equal_t50 |
| E03 | Three-Classifier Weighted Probability Ensemble | M15:M06:M02 = 5:3:1; threshold 0.50 | D_Joint_Equal_t50 |
| E04 | **Selected Three-Classifier Weighted Probability Ensemble** | Same three members and weights; threshold 0.35 | D_Joint_Equal_t35 |

The four partition models are internal components of E01, not four separate deployment systems. E04 is the selected deployment candidate, not independently validated. Its three members share two feature extractors in the proposed packaged implementation; this is not a single network with merged learned weights.

## Training lineage

```mermaid
flowchart TD
    P[ImageNet pretrained MobileNetV3-Small] --> M01[M01 20-image baseline]
    P --> M02[M02 Boreal equal weights]
    P --> M03[M03 Boreal imbalance weights]
    P --> M04[M04 Boreal double weights]
    M03 --> M05[M05 Pyro-SDIS fine-tuning]
    M03 --> M06[M06 Multi-source fine-tuning]
    M06 --> M07[M07 Local-image adaptation]
    M07 --> M08[M08 Equal-weight adaptation]
    M07 --> M09[M09 Smoke weight 2]
    M07 --> M10[M10 Smoke-free weight 2]
    M07 --> M11[M11 Smoke weight 4]
    M07 --> M12[M12 Partition A]
    M07 --> M13[M13 Partition B]
    M07 --> M14[M14 Partition C]
    M07 --> M15[M15 Partition D]
    M12 --> E01[E01 Majority ensemble]
    M13 --> E01
    M14 --> E01
    M15 --> E01
    M15 --> E04[E04 Weighted probability ensemble]
    M06 --> E04
    M02 --> E04
```

[Unified evaluation](evidence/2026-12-11/README.md) · [Historical experiments](README.md) · [Original CSV evidence](evidence/2026-12-11/historical/)
