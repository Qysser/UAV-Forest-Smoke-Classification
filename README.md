# Forest Guard | UAV Forest Smoke Classification

**Abdul Mohaimen Raad · Politehnica University of Timișoara (UPT)**  
Smart Vehicle Systems: AI Foundations · Embedded AI

This research investigates how a lightweight image classifier can distinguish **visible smoke from smoke-free scenes** in forest monitoring. It compares training-data sources, class-loss weights, and combinations of trained classifiers. The visual classifier is the image-analysis component of the integrated ground–air monitoring architecture.

**Project vision — autonomous, persistent environmental monitoring.** Forest Guard aims to operate as an integrated ground–air monitoring system that continuously acquires environmental observations, analyses sensor and image data, refreshes location-linked weather and historical context, and automatically maintains an evolving environmental database. Routine monitoring, data processing and record updates are intended to require no manual intervention. Human involvement is reserved for exceptional situations: suspected or confirmed fire requiring response, maintenance or system faults, and unresolved uncertainty after automated reassessment. The objective is to minimise such exceptions and maximise continuous autonomous operation.

**[Research questions](#1-research-questions) · [Project map](#2-project-map) · [Results](#3-results) · [Model catalogue](research/model-catalogue.md) · [Experiments and evidence](research/README.md) · [Application](app/README.md) · [Ground station](https://github.com/Qysser/Forest-Monitor-Ground-Air)**

## 1. Research questions

1. How do false alarms and missed smoke change after training on images from a different source? (Transfer learning / domain adaptation.)
2. How does changing the relative loss weight of smoke and smoke-free images affect false alarms and missed smoke? (Class weighting.)
3. Does independently adapting a classifier to different training subsets improve classification when their predictions are combined? (Ensemble learning / majority voting.)
4. Can combining classifiers with high accuracy and classifiers with high smoke recall outperform the best individual classifier? (Complementary errors / soft voting.)
5. How do ensemble weights and the decision threshold affect the trade-off between missed smoke and false alarms? (Weighted soft voting / threshold selection.)
6. Can location-linked weather, ground-sensor observations and fire-history data improve autonomous environmental assessment without suppressing valid visual smoke alerts? (Context-aware multimodal fusion; future research.)
7. Can continuous, automated environmental data acquisition and knowledge-base updates reduce routine human involvement while maintaining reliable monitoring and exception reporting? (Persistent monitoring / exception-based intervention; future research.)

Questions 1–5 have exploratory experimental evidence; questions 6–7 are open research directions.

## 2. Project map

```mermaid
flowchart TD
    FG[Forest Guard] --> AI[Visual smoke classification]
    FG --> G[Ground sensing and station]
    FG --> ENV[Environmental context]
    AI --> DS[Datasets and preprocessing]
    AI --> TR[Transfer learning and class weighting]
    AI --> EN[Ensemble learning]
    DS --> EV[Unified evaluation]
    TR --> EV
    EN --> EV
    EV --> OUT[Selected visual model]
    G --> INT[Future autonomous environmental assessment]
    ENV --> INT
    OUT --> INT
    INT --> DB[Automatic environmental database update]
    DB --> LOOP[Continuous monitoring cycle]
    LOOP --> G
    INT -.-> EX{Exceptional condition?}
    EX -->|Fire response| H[Human intervention if required]
    EX -->|Maintenance or unresolved uncertainty| H
    EX -->|No| LOOP
    style OUT fill:#dbeafe,stroke:#2563eb,color:#172554
    style INT stroke-dasharray:5 5
```

Open the topic that interests you:

| Research area | Explore |
|---|---|
| Project architecture and academic methods | [Scientific diagrams](docs/architecture.md) |
| Names and training lineage of all models | [Model catalogue](research/model-catalogue.md) |
| Training methodology, datasets and early experiments | [Research archive](research/README.md) |
| Latest unified comparison and experimental limits | [Results report](research/evidence/2026-12-11/README.md) |
| Raw per-image predictions and CSV metrics | [Evidence directory](research/evidence/2026-12-11/historical/) |
| Desktop classifier and setup | [Application guide](app/README.md) |
| Weather integration | [Internet context prototype](app/context/README.md) |
| Ground station, sensing and UAV integration | [Forest Monitor — Ground–Air](https://github.com/Qysser/Forest-Monitor-Ground-Air) · [Fieldwork roadmap](research/fieldwork-roadmap.md) |

<details>
<summary><strong>Data sources and training design</strong></summary>

The project uses Boreal Forest Fire, Pyro-SDIS, D-Fire and smaller local image collections. The early classifiers adapt an ImageNet-pretrained network by replacing its classification head; later training updates selected feature blocks. Subsequent local experiments keep feature layers fixed and vary training subsets or class weights.

[Dataset links and training details](research/README.md) · [Class-weight experiment](research/personal_photos/README.md)
</details>

<details>
<summary><strong>What does ensemble learning mean here?</strong></summary>

A hard-voting ensemble counts class decisions; a soft-voting ensemble averages smoke scores. A weighted soft-voting ensemble assigns different influence to its members. The selected candidate combines a partition-adapted classifier, a multi-source classifier and a high-recall Boreal classifier. The weights and threshold were explored on the available collections, not independently validated.

[See the model catalogue](research/model-catalogue.md) · [See the ensemble architecture](docs/architecture.md#weighted-ensemble)
</details>

## 3. Results

### Earlier controlled comparisons

| Research change | Observed outcome | Evaluation collection |
|---|---|---|
| Increase smoke-free class loss weight from 1 to 16.43 | False alarms 28 → 15; misses 1 → 2 | 1,132 Karkkila entries |
| Further train on Pyro-SDIS and D-Fire instead of Boreal-only training | Accuracy 54.48% → 85.11%; false alarms 1,759 → 152; misses 201 → 489 | Same 4,306 D-Fire entries |

These are separate historical evaluations, not directly interchangeable with the later pooled comparison. The training-source comparison also changes other training factors. [Original experiments](research/README.md)

### Unified evaluation (11 December 2026)

| System | Accuracy | Smoke recall | False alarms | Missed smoke |
|---|---:|---:|---:|---:|
| 20-Image Boreal Baseline (M01) | 65.56% | 93.88% | 1,771 | 229 |
| Multi-Source Fine-Tuned Classifier (M06) | 82.04% | 76.12% | 149 | 894 |
| Best individual classifier by accuracy (M15) | 82.27% | 76.52% | 151 | 879 |
| Four-Partition Majority-Voting Ensemble (E01) | 81.94% | 75.96% | 144 | 884 |
| All-Classifier Equal-Weight Probability Ensemble (E02) | 85.55% | 84.03% | 241 | 598 |
| **Selected Three-Classifier Weighted Probability Ensemble (E04)** | **87.43%** | **89.45%** | **335** | **395** |

E01 deferred 21 entries for review, counted in the total denominator. E04 uses a 0.35 decision threshold; the individual classifiers and E02 use their original argmax/0.50 rules. A same-threshold comparison is needed to isolate the effect of ensembling.

![Accuracy and smoke recall comparison](docs/figures/unified-results.svg)

**Interpretation:** E04 is the selected visual candidate. Compared with M15, it missed 484 fewer smoke entries, while producing 184 additional false alarms. Combining the four closely related classifiers by majority voting did not improve overall accuracy.

> **Evaluation limitations:** The 5,808 pooled test entries include 1,664 exact image hashes shared between collections. Earlier training/test overlap has not been ruled out. Scores are not calibrated probabilities. The ensemble was selected using previously inspected data, so 87.43% is exploratory, not independent final validation.

[Full results and raw evidence](research/evidence/2026-12-11/README.md)

## 4. Selected visual architecture

```mermaid
flowchart LR
    I[RGB image] --> F[Shared adapted feature extractor]
    I --> B[Boreal pretrained feature extractor]
    F --> D[M15 Partition-D classifier]
    F --> J[M06 Multi-source classifier]
    B --> E[M02 Boreal equal-weight classifier]
    D -->|Weight 5| W[Weighted smoke score]
    J -->|Weight 3| W
    E -->|Weight 1| W
    W --> T{Score at least 0.35?}
    T -->|Yes| S[Smoke]
    T -->|No| N[No smoke]
```

The proposed deployment package preserves two distinct feature extractors and three classification heads. The weighted score is (5 × M15 + 3 × M06 + M02) / 9. It is not a calibrated probability of fire.

The public desktop code currently loads M07 (Local-Image Adapted Classifier). The locally packaged E04 checkpoint and updated GUI have not yet been published. The weather module is available as a separate read-only prototype.

## 5. Ground–air project ecosystem

```mermaid
flowchart LR
    G[Ground sensor observations] --> GS[Ground-station software]
    U[UAV images] --> V[Visual AI research]
    W[Weather API] --> C[Environmental context]
    H[Historical fire data - planned] -.-> C
    GS -.-> R[Autonomous environmental assessment]
    V -.-> R
    C -.-> R
    R --> DB[Continuously updated environmental database]
    DB --> L[Next monitoring cycle]
    L -.-> GS
    R -.-> X[Exception notification: fire, fault, unresolved uncertainty]
```

Solid connections describe component roles; dashed connections indicate planned integration. Routine information collection, assessment and database updates are designed to be automatic. Human involvement is an exception path for fire response, maintenance and unresolved uncertainty.

- **[Forest Monitor — Ground–Air](https://github.com/Qysser/Forest-Monitor-Ground-Air):** ground-station development and field-trial records.
- **[UAV Forest Smoke Classification](https://github.com/Qysser/UAV-Forest-Smoke-Classification):** image classification, model research, and evaluation evidence.
- **[Weather context prototype](app/context/README.md):** network data acquisition, with fusion and historical fire data still planned.

## 6. Reproduction and status

| Component | Status |
|---|---|
| Individual classifiers and unified historical evaluation | Experimental results recorded |
| Ensemble experiments | Aggregate results recorded; original probability files pending publication |
| Selected packaged ensemble and updated GUI | Local candidate; public files pending |
| Weather acquisition | Prototype published |
| Multimodal fusion and independent field validation | Planned |
| Persistent autonomous monitoring and automatic environmental database updates | Planned integration |

[Training scripts](research/scripts/README.md) · [Application setup](app/README.md) · [Evidence catalogue](research/evidence/2026-12-11/README.md)


## Integrated Forest Guard desktop

The shared application and its development roadmap are maintained in the [desktop integration branch](https://github.com/Qysser/Forest-Monitor-Ground-Air/tree/integration/forest-guard-desktop/desktop). This work integrates registered sensor observations, environmental context and the evaluated visual classification component while preserving this repository's independent research and engineering history.


## 7. Course presentation and closed environmental experiment — 11 December 2026

The full research and engineering history above is retained. The course presentation is a separate, deliberately narrow deliverable, not a replacement for the project documentation.

**Proposed course research question (pending student approval):** How does training MobileNetV3-Small with additional smoke-image datasets affect false alarms and missed smoke?

- [Course presentation plan](research/course-presentation.md)
- [Failed experiment — تجربة فاشلة — CLOSED](research/archive/2026-12-11-failed-environmental-experiment/README.md): environmental anomaly detection and next-day thermal-detection prediction, documented as negative results; neither demonstrated an improvement in smoke classification.
- [Desktop V1.4.0](https://github.com/Qysser/Forest-Monitor-Ground-Air/commit/79cfa375b608c6184ee356e9ec4cf650f6900c31): context display and history, default D + Joint consensus, with historical E04 available separately. The architecture and status descriptions above describe the earlier research snapshot, not the current default deployment.

No existing research files, diagrams or historical evidence have been removed. The environmental experiment is closed for further development within the course scope.
