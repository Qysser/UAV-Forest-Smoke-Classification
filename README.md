# Forest Smoke Classification Using MobileNetV3-Small

**Abdul Mohaimen Raad · Politehnica University of Timișoara · Smart Vehicle Systems: AI Foundations · Embedded AI**

## Final course scope — frozen
**Research question:** Can a lightweight MobileNetV3-Small neural network effectively distinguish smoke from smoke-free forest images?

The project focuses on binary smoke/no-smoke classification using transfer learning, training-data changes and CPU inference. The broader Forest Guard engineering platform is not required for the course presentation.

- [15-minute presentation plan and submission checklist](research/course-presentation.md)
- [Training methods and datasets](research/README.md)
- [Model catalogue](research/model-catalogue.md)
- [Evaluation evidence](research/evidence/2026-12-11/README.md)
- [Application](app/README.md)
- [Integrated desktop V1.4.0](https://github.com/Qysser/Forest-Monitor-Ground-Air/commit/79cfa375b608c6184ee356e9ec4cf650f6900c31)

## Representative exploratory results
| Classifier | Accuracy | Smoke recall | False alarms | Missed smoke |
|---|---:|---:|---:|---:|
| M01 20-image pilot | 65.56% | 93.88% | 1771 | 229 |
| M06 multi-source | 82.04% | 76.12% | 149 | 894 |
| M15 partition D | 82.27% | 76.52% | 151 | 879 |
| E04 weighted ensemble | 87.43% | 89.45% | 335 | 395 |

These are pooled historical 5,808 evaluation entries, including 1,664 cross-collection matching hashes. Training overlap is not ruled out; results are exploratory. Changes in training data and class weights are not isolated causal effects. The desktop currently defaults to D + Joint agreement, not E04. CPU demonstration is not proof of embedded-device performance.

## Closed environmental experiment — تجربة فاشلة
[Failed experiment: environmental anomaly and next-day thermal detection](./research/archive/2026-12-11-failed-environmental-experiment/README.md)

Isolation Forest and Random Forest each captured only 2 of 28 satellite detection days in their respective evaluations. No improvement to smoke image classification was established. Environmental research is closed for the course; no further model development planned. Historical work remains preserved.

[Previous broader research scope and README (immutable snapshot)](https://github.com/Qysser/UAV-Forest-Smoke-Classification/blob/f660814c730004b9983c11934fb230163f45b725/README.md)
