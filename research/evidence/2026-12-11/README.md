# Unified visual smoke evaluation — 11 December 2026

This report documents exploratory results; the two collections share 1,664 exact image hashes. The 5,808 pooled entries are not independent unique images. Earlier training/test overlap has not been ruled out. No calibrated probabilities or independent final validation are claimed.

## Selected deployment candidate

**E04 — Selected Three-Classifier Weighted Probability Ensemble.** Weighted soft voting: M15 Partition-D Adapted Classifier (5), M06 Multi-Source Fine-Tuned Classifier (3), M02 Boreal Equal-Weight Classifier (1), threshold 0.35. Pooled: 5,078/5,808 correct (87.43%), smoke recall 89.45%, 335 false alarms, 395 missed smoke. Second collection: 2,276/2,628 correct (86.61%), recall 88.04%, 152 false alarms, 200 missed smoke. Selection and evaluation sets overlap, so the latter is not independent.

| System | Accuracy | Smoke recall | False alarms | Misses |
|---|---:|---:|---:|---:|
| 20-Image Boreal Baseline (M01) | 65.56% | 93.88% | 1771 | 229 |
| Boreal Equal-Weight Classifier (M02) | 65.79% | 97.57% | 1896 | 91 |
| Boreal Imbalance-Weighted Classifier (M03) | 67.06% | 92.36% | 1627 | 286 |
| Boreal Double-Weight Classifier (M04) | 66.46% | 93.16% | 1692 | 256 |
| Pyro-SDIS Fine-Tuned Classifier (M05) | 48.09% | 33.09% | 510 | 2505 |
| Multi-Source Fine-Tuned Classifier (M06) | 82.04% | 76.12% | 149 | 894 |
| Local-Image Adapted Classifier (M07) | 81.44% | 74.76% | 133 | 945 |
| Local Equal-Weight Adaptation (M08) | 81.42% | 74.71% | 132 | 947 |
| Local Smoke-Weighted Adaptation (2×) (M09) | 81.84% | 75.64% | 143 | 912 |
| Local Smoke-Free-Weighted Adaptation (2×) (M10) | 80.87% | 73.50% | 119 | 992 |
| Local Smoke-Weighted Adaptation (4×) (M11) | 82.13% | 76.26% | 149 | 889 |
| Four-Partition Majority-Voting Ensemble (E01) | 81.94% | 75.96% | 144 | 884 |
| All-Classifier Equal-Weight Probability Ensemble (E02) | 85.55% | 84.03% | 241 | 598 |
| Three-Classifier Weighted Probability Ensemble (E03) | 83.92% | 80.13% | 190 | 744 |
| Selected Three-Classifier Weighted Probability Ensemble (E04) | 87.43% | 89.45% | 335 | 395 |

Individual A–D results are retained in the historical CSVs as component diagnostics, not separate deployment systems. ABCD voting deferred 21 entries, including 16 smoke entries (recall includes deferrals in denominator). The selected ensemble and M15 Partition-D Adapted Classifier operate at different thresholds; an equal-threshold comparison is needed to isolate ensemble benefit.

The historical CSV files are uploaded. Soft-voting metrics above are transcribed from the user's execution log; the original probability CSVs and packaged final checkpoint are not yet uploaded. The legacy desktop app on main remains unchanged until the final checkpoint and app are supplied.

## Next phase
Persistent autonomous environmental monitoring through weather-context acquisition, geospatial metadata, multimodal assessment and automatic environmental database updates. Human intervention is an exceptional path for fire response, maintenance and unresolved uncertainty. Weather will not suppress a visual smoke alert. The prototype does not authorise aircraft operations, and integrated continuous monitoring remains a research objective.

[Model catalogue and traceability](../../model-catalogue.md) · [Scientific diagrams](../../../docs/architecture.md) · [Scientific-name individual comparison CSV](scientific_model_comparison.csv)
