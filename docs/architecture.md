# Scientific architecture and experiment maps

[Return to project overview](../README.md) · [Model catalogue](../research/model-catalogue.md)

## Data and image processing

```mermaid
flowchart LR
    A[Boreal Forest Fire] --> D[Label harmonisation]
    B[Pyro-SDIS] --> D
    C[D-Fire and local images] --> D
    D --> H[Hash checks and split audit]
    H --> T[Training images]
    H --> V[Evaluation images]
    T --> M[Model training]
    V --> E[Evaluation]
    M --> E
    E --> R[Accuracy, recall, FA, FN]
```

The target is binary visible-smoke classification. Hash checks detect byte-identical images; they do not prove independence of different frames from the same event. The unified evaluation identified overlap between test collections. Future splits should group images by flight, video or event.

## Transfer learning

```mermaid
flowchart TD
    I[RGB image] --> P[Resize and normalise]
    P --> F[MobileNetV3-Small convolutional features]
    F --> A[Global average pooling]
    A --> V[576 feature values]
    V --> L[Linear binary head]
    L --> S[Softmax scores]
    T[Labels] --> X[Cross-entropy loss]
    L --> X
    X --> O[Adam optimisation]
    O -.-> L
    O -.->|Partial fine-tuning only| F
```

Pretrained feature reuse reduces the amount of training needed. The initial and later head-only adaptations keep feature weights fixed. The multi-source and Pyro-SDIS stages update selected feature blocks as well as the head. Class weights modify the loss contribution, not the final voting weights.

## Class weighting

```mermaid
flowchart LR
    Y[True class] --> W[Class-specific loss weight]
    P[Predicted scores] --> CE[Cross-entropy]
    W --> CE
    CE --> O[Optimisation]
    O --> M[Updated classifier]
```

Changing the smoke-free class weight can reduce false alarms but may increase missed smoke. The observed effects depend on the dataset and training conditions.

## Weighted ensemble

```mermaid
flowchart TD
    I[One image] --> F1[Adapted feature extractor]
    I --> F2[Boreal feature extractor]
    F1 --> M15[M15 Partition-D adapted head]
    F1 --> M06[M06 Multi-source head]
    F2 --> M02[M02 Boreal equal-weight head]
    M15 -->|5| SUM[Weighted mean of smoke scores]
    M06 -->|3| SUM
    M02 -->|1| SUM
    SUM --> T{Threshold 0.35}
    T --> S[Binary smoke decision]
```

The selected candidate uses two feature groups and three heads, with score = (5p15 + 3p06 + p02)/9. This differs from class-loss weighting: voting weights are applied at inference, not during training.

## Error analysis

```mermaid
flowchart TD
    R[Reference label] --> C[Compare with prediction]
    P[Model prediction] --> C
    C --> TP[True positive]
    C --> TN[True negative]
    C --> FP[False alarm]
    C --> FN[Missed smoke]
    C --> RV[Deferred for review - voting only]
```

Selected E04: TP 3,349; TN 1,729; FP 335; FN 395. Pooled entries = 5,808; accuracy 87.43%, recall 89.45%. The collection is not independent.

## Future autonomous multimodal integration

```mermaid
flowchart TD
    I[Visual smoke score] --> R[Automatic environmental assessment]
    S[Timestamped ground observations] -.-> R
    G[Geospatial metadata] --> W[Weather context prototype]
    W -.-> R
    H[Historical fire observations] -.-> R
    R --> DB[Automatic environmental database update]
    DB --> N[Next observation cycle]
    N -.-> S
    R --> E{Exceptional condition?}
    E -->|Normal| N
    E -->|Fire response| X[Exception notification]
    E -->|Maintenance or unresolved uncertainty| X
    X --> P[Human intervention when required]
    W -.-> F[Separate operational constraints assessment]
    F --> Q[Defer unsafe or unauthorised operations]
```

Weather and fire history can inform context and prioritisation, but must not erase positive visual evidence. Routine processing and database updates are intended to be autonomous. The exception path covers fire response, faults or maintenance, and unresolved uncertainty after automated reassessment. Exception frequency must be measured, not presumed. No automatic flight authorisation is provided by the weather prototype; legally required supervision and operational safety constraints remain applicable. Dashed edges describe planned integration.

## Persistent environmental knowledge loop

```mermaid
flowchart TD
    A[Continuous ground observations and periodic survey data] --> B[Timestamp and geospatial metadata]
    B --> C[Automatic quality and freshness checks]
    C --> D[Visual AI and environmental context analysis]
    D --> E[Update environmental database]
    E --> F[Compare new and previous observations]
    F --> G[Refresh environmental state and monitoring priorities]
    G --> A
    F -.-> X[Exceptional conditions]
    X --> Y[Fire response, maintenance, unresolved uncertainty]
    Y --> Z[Notify responsible human when intervention is required]
```

This is the target architecture, not a claim of continuous field operation already demonstrated. Automated data acquisition, analysis, context refresh and database updates are distinct from automatic changes to neural-network weights. The deployed classifier remains versioned and fixed unless a separately validated model update is adopted. Records must preserve provenance, timestamps, quality status and uncertainty. Periodic survey data are considered only within authorised and safe operating conditions.

## Course concepts

| Concept | Application |
|---|---|
| Supervised learning | Labelled binary smoke images |
| CNN and feature extraction | MobileNetV3-Small |
| Transfer learning and partial fine-tuning | Pretrained weights and selected trainable layers |
| Cross-entropy and class weighting | Training loss and class imbalance |
| Optimisation | Adam and learning-rate selection |
| Ensemble learning | Hard and soft voting |
| Decision threshold | Smoke score to binary decision |
| Edge / embedded AI | CPU inference demonstration; embedded hardware deployment not established |
| Evaluation | Confusion matrix, recall, precision, accuracy and error analysis |

[Ground-station repository](https://github.com/Qysser/Forest-Monitor-Ground-Air) · [Weather acquisition](../app/context/README.md)
