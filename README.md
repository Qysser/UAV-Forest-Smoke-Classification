# Forest Guard | UAV Forest Smoke Classification

**False Alarm Reduction in CNN-Based Forest Smoke Classification Using MobileNetV3-Small**  
*Improving Classification Reliability While Minimizing Missed Smoke Detections*

**Abdul Mohaimen Raad · Politehnica University of Timișoara (UPT)**  
Smart Vehicle Systems: AI Foundations · Embedded AI

This research investigates how to reduce false smoke alarms while minimizing missed detections using a lightweight CNN-based image classifier. Repeated false alerts can undermine confidence in automated monitoring, cause alarm fatigue, and increase operational costs through unnecessary inspections and UAV missions. Missing visible smoke, however, may delay recognition of a potential wildfire.

MobileNetV3-Small was selected for its lightweight architecture, pretrained visual features and suitability for local CPU inference. The project evaluates class weighting, multi-source fine-tuning, ensemble learning and decision threshold selection. It also proposes a secondary verification path for potentially missed smoke observations.

**[Download Academic Edition](https://github.com/Qysser/UAV-Forest-Smoke-Classification/releases/download/academic-v1.0.0/ForestGuard_AI_AutoSetup_Windows.zip) · [Research objectives](#1-research-objectives) · [Project map](#2-project-map) · [Results](#3-results) · [Selected architecture](#4-selected-visual-architecture) · [Ground–air ecosystem](#5-groundair-project-ecosystem) · [Reproduction and status](#6-reproduction-and-status)**


## 30 December 2026 — academic freeze and physical integration milestone

The visual study remains frozen for the course; no new model training or threshold selection was performed. The wider ForestGuard Desktop 1.5.11 engineering prototype now has [outdoor arrival-triggered camera/SD field evidence](https://github.com/Qysser/Forest-Monitor-Ground-Air/blob/f995c7c488422178d347262ef912a8204ffa6ec7/evidence/field-trial-2026-12-30/README.md): six completed images, one incomplete, with a recorded hold-ceiling stop and operator-reported battery exhaustion. Earlier ground runs demonstrated image import and local AI inference. Outdoor images are from an engineering trial, not a labelled independent forest-smoke dataset. The field evidence does **not** change any reported AI metrics or validate the classifier on wildfire scenes. 

The next phase is the scientific report and presentation: distinguish individual models, exploratory E04 (87.43% pooled accuracy with overlapping hashes), and the deployed D + Joint agreement policy. Preserve the standalone Academic Edition and its actual Windows .venv setup; record package versions and reproducibility details. Future embedded inference and multimodal fusion remain research directions.

## Academic Edition — Windows quick start

The standalone academic application uses the existing **D + Joint agreement policy** (threshold 0.50). It runs locally on the CPU and does not retrain the classifiers.

**[Download ForestGuard_AI_AutoSetup_Windows.zip](https://github.com/Qysser/UAV-Forest-Smoke-Classification/releases/download/academic-v1.0.0/ForestGuard_AI_AutoSetup_Windows.zip)** (Windows x64, 6.78 MiB) · [Release notes](https://github.com/Qysser/UAV-Forest-Smoke-Classification/releases/tag/academic-v1.0.0)

1. Download the ZIP above and extract it to a writable folder.
2. Double-click **`Start_ForestGuard.cmd`** (Windows Command Script).
3. On the first run, the launcher creates its private `.venv` environment, finds or installs Python 3.12 x64 if necessary, downloads the required CPU libraries and runs the functional checks. Internet access is required for first-time setup.
4. When the application opens, select a forest image and click **Analyse image**. After successful setup, subsequent launches reuse the installed environment.

![Annotated Windows start guide: double-click Start_ForestGuard.cmd](docs/figures/academic-windows-start-guide.webp)

The PowerShell script runs automatically; it does not need to be opened manually. The libraries installed at setup are PyTorch (CPU), Torchvision, NumPy, Pillow, SymPy, NetworkX, filelock, fsspec, Jinja2, MarkupSafe, mpmath, setuptools and typing_extensions. The `.venv` folder is created automatically and should not be edited manually.

### Academic application interface

![ForestGuard AI Academic Edition running on Windows](docs/figures/academic-windows-interface.webp)

*Actual application screenshot supplied by the author after successful first-run setup on Windows, 26 December 2026.* The initial screen awaits an image; it is not evidence of a particular classification outcome. The author reported that the application worked. Clean-Windows installation without Python and offline relaunch have not been independently tested. The release includes the original checkpoint, not training images or the private report.

[Academic release status and remaining checks](research/ACADEMIC_RELEASE_STATUS.md)

## 1. Research objectives

**Research question:** How can MobileNetV3-Small be improved to reduce false alarms while minimizing missed smoke detections in forest imagery?

| Research direction | Purpose |
|---|---|
| Class weighting | Reduce bias towards smoke-positive training images. |
| Multi-source fine-tuning | Adapt visual features to more diverse imagery. |
| Ensemble learning | Exploit complementary classifier errors. |
| Decision threshold selection | Balance false alarms and missed smoke. |
| Secondary verification (proposed) | Reassess negative visual decisions when independent evidence suggests a potential fire. |

The first four directions have exploratory experimental evidence. Secondary verification and autonomous multimodal assessment remain future research. This is image-level smoke classification, not fire confirmation or smoke localization.

Background: [Hashemzadeh et al., 2022 — CNN-based smoke detection and false alarms](https://doi.org/10.1016/j.asoc.2022.109496) · [Howard et al., 2019 — Searching for MobileNetV3](https://arxiv.org/abs/1905.02244)

## 2. Project map

```mermaid
flowchart TD
    A[Forest smoke classification] --> B[MobileNetV3-Small baseline]
    B --> C[Class weighting]
    C --> D[Multi-source fine-tuning]
    D --> E[Individual classifiers]
    E --> F[Ensemble and threshold experiments]
    E --> G[Comparative evaluation]
    F --> G
    G --> H[Selected visual candidate E04]
    H -.-> I[Proposed secondary verification]
    style H fill:#dceee0,stroke:#36734c,color:#173d29
    style I stroke-dasharray:5 5
```

| Research area | Explore |
|---|---|
| Scientific diagrams and architecture | [Architecture](docs/architecture.md) |
| Model names and training lineage | [Model catalogue](research/model-catalogue.md) |
| Datasets, training and early experiments | [Research archive](research/README.md) |
| Unified evaluation and limitations | [Results report](research/evidence/2026-12-11/README.md) |
| Per-image predictions and CSV metrics | [Evidence directory](research/evidence/2026-12-11/historical/) |
| Desktop classifier and setup | [Application guide](app/README.md) |
| Weather acquisition | [Internet context prototype](app/context/README.md) |
| Ground sensing and UAV integration | [Ground–Air project](https://github.com/Qysser/Forest-Monitor-Ground-Air) · [Fieldwork roadmap](research/fieldwork-roadmap.md) |

<details>
<summary><strong>Data sources and training design</strong></summary>

Boreal Forest Fire, Pyro-SDIS, D-Fire and smaller local image collections are used. Early experiments replace the ImageNet-pretrained classification head. Later experiments selectively fine-tune feature blocks or vary training subsets and class weights with fixed feature extractors.

[Dataset links and training details](research/README.md) · [Class-weight experiment](research/personal_photos/README.md)
</details>

<details>
<summary><strong>Ensemble methods</strong></summary>

Majority voting combines class decisions. Equal-weight soft voting averages smoke scores; weighted soft voting assigns different influence to classifiers. Ensemble members and thresholds were explored on available evaluation data and have not been independently validated.

[Model catalogue](research/model-catalogue.md) · [Ensemble architecture](docs/architecture.md#weighted-ensemble)
</details>

## 3. Results

### Earlier experiments

| Research change | Observed outcome | Evaluation collection |
|---|---|---|
| Increase smoke-free class loss weight from 1 to 16.43 | False alarms 28 → 15; misses 1 → 2 | 1,132 Karkkila entries |
| Further train on Pyro-SDIS and D-Fire instead of Boreal-only training | Accuracy 54.48% → 85.11%; false alarms 1,759 → 152; misses 201 → 489 | Same 4,306 D-Fire entries |

These are separate historical evaluations, not interchangeable with the pooled evaluation below. The training-source comparison also changes other training factors. [Original experiments](research/README.md)

### Unified evaluation (11 December 2026)

| System | Accuracy | Smoke recall | False alarms | Missed smoke |
|---|---:|---:|---:|---:|
| 20-Image Boreal Baseline (M01) | 65.56% | 93.88% | 1,771 | 229 |
| Multi-Source Fine-Tuned Classifier (M06) | 82.04% | 76.12% | 149 | 894 |
| Best individual classifier by accuracy (M15) | 82.27% | 76.52% | 151 | 879 |
| Four-Partition Majority-Voting Ensemble (E01) | 81.94% | 75.96% | 144 | 884 |
| All-Classifier Equal-Weight Probability Ensemble (E02) | 85.55% | 84.03% | 241 | 598 |
| **Selected Three-Classifier Weighted Probability Ensemble (E04)** | **87.43%** | **89.45%** | **335** | **395** |

![Accuracy and smoke recall comparison](docs/figures/unified-results.svg)

**Main finding:** E04 offers a better balance of the two error types in the exploratory evaluation. Relative to M01, it reduces false alarms from 1,771 to 335 (81.08%) but increases missed smoke from 229 to 395. Relative to M15, it recovers a net 484 smoke detections at the cost of 184 additional false alarms. E04 is the selected candidate, not the best model on every metric. Majority voting among four closely related classifiers did not improve overall accuracy.

E01 deferred 21 entries for review, counted in the total denominator. E04 uses a 0.35 decision threshold; individual classifiers and E02 use their original argmax/0.50 rules. A same-threshold comparison is needed to isolate the effect of ensembling.

> **Evaluation limitations:** The 5,808 pooled test entries include 1,664 exact image hashes shared between collections. Earlier training/test overlap has not been ruled out. Scores are not calibrated probabilities. The ensemble was selected using previously inspected data, so 87.43% is exploratory, not independent final validation. Operational cost savings have not been measured.

[Full results and raw evidence](research/evidence/2026-12-11/README.md)

## 4. Selected visual architecture

```mermaid
flowchart LR
    I[RGB image] --> F[Shared adapted feature extractor]
    I --> B[Boreal feature extractor]
    F --> D[M15 classifier]
    F --> J[M06 classifier]
    B --> E[M02 classifier]
    D -->|5| W[Weighted smoke score]
    J -->|3| W
    E -->|1| W
    W --> T{Score at least 0.35?}
    T -->|Yes| S[Smoke]
    T -->|No| N[No smoke]
    style W fill:#dceee0,stroke:#36734c,color:#173d29
```

The proposed deployment package preserves two distinct feature extractors and three classification heads:

`Smoke score = (5 × M15 + 3 × M06 + M02) / 9`

This is a weighted classification score, not a calibrated probability of fire. The public desktop code currently loads M07 (Local-Image Adapted Classifier). The locally packaged E04 checkpoint and updated GUI have not yet been published.

## 5. Ground–air project ecosystem

The wider Forest Guard vision is persistent, autonomous environmental monitoring: routine observation, assessment and database updates should require minimal human intervention. Human involvement is intended for fire response, maintenance and unresolved uncertainty.

```mermaid
flowchart TD
    U[UAV images] --> V[Visual smoke classifier]
    G[Ground sensors] --> C[Independent environmental observations]
    W[Weather context] --> C
    H[Historical fire data - planned] -.-> C
    V --> D{Visual smoke decision}
    D -->|Smoke| A[Visual alert]
    D -->|No smoke| N[Continue monitoring]
    C -.-> R[Proposed secondary verification]
    N -.->|Contradictory evidence| R
    R -.-> I[Acquire and reassess images]
    I -.-> V
    R -.-> X[Escalate unresolved uncertainty]
    A -.-> DB[Planned autonomous monitoring database]
    N -.-> DB
    DB -.-> G
    style R stroke-dasharray:5 5
    style DB stroke-dasharray:5 5
```

Dashed connections indicate proposed integration. The secondary verification mechanism is intended to address potentially missed smoke without suppressing valid visual alerts. Its effectiveness has not yet been demonstrated.

- [Forest Monitor — Ground–Air](https://github.com/Qysser/Forest-Monitor-Ground-Air): ground-station development and fieldwork.
- [UAV Forest Smoke Classification](https://github.com/Qysser/UAV-Forest-Smoke-Classification): visual AI research and evaluation.
- [Weather context prototype](app/context/README.md): published data-acquisition prototype; fusion and historical fire data are planned.

## 6. Reproduction and status

| Component | Status |
|---|---|
| Individual classifiers and unified evaluation | Experimental results recorded |
| Ensembles | Aggregate results recorded; original probability files pending publication |
| Selected E04 research package | Local exploratory candidate; distinct from the Academic Edition |
| Academic Edition (D + Joint) | [Published Windows v1.0.0](https://github.com/Qysser/UAV-Forest-Smoke-Classification/releases/tag/academic-v1.0.0); automatic setup and app launch confirmed on author's Windows PC |
| Weather acquisition | Prototype published |
| Secondary verification, multimodal fusion and independent field validation | Planned |
| Persistent autonomous monitoring and automatic environmental database updates | Planned integration |

[Training scripts](research/scripts/README.md) · [Application setup](app/README.md) · [Evidence catalogue](research/evidence/2026-12-11/README.md)

## Integrated Forest Guard desktop

The shared application and development roadmap are maintained in the [desktop integration branch](https://github.com/Qysser/Forest-Monitor-Ground-Air/tree/integration/forest-guard-desktop/desktop). This work brings together sensor observations, environmental context and visual classification while preserving the independent research history.

## Closed environmental experiment — تجربة فاشلة

[Failed experiment — CLOSED](https://github.com/Qysser/UAV-Forest-Smoke-Classification/tree/archive/failed-environmental-experiment/research/archive/2026-12-11-failed-environmental-experiment). Environmental anomaly and next-day thermal-detection experiments are archived separately; no improvement to smoke classification was demonstrated.
