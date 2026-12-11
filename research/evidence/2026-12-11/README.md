# Unified visual smoke evaluation — 11 December 2026

This report documents exploratory results; the two collections share 1,664 exact image hashes. The 5,808 pooled entries are not independent unique images. Earlier training/test overlap has not been ruled out. No calibrated probabilities or independent final validation are claimed.

## Selected deployment candidate

Weighted soft voting: D (5), Joint (3), Equal (1), threshold 0.35. Pooled: 5,078/5,808 correct (87.43%), smoke recall 89.45%, 335 false alarms, 395 missed smoke. Second collection: 2,276/2,628 correct (86.61%), recall 88.04%, 152 false alarms, 200 missed smoke. Selection and evaluation sets overlap, so the latter is not independent.

| System | Accuracy | Smoke recall | False alarms | Misses |
|---|---:|---:|---:|---:|
| Pilot | 65.56% | 93.88% | 1771 | 229 |
| Equal | 65.79% | 97.57% | 1896 | 91 |
| Weighted | 67.06% | 92.36% | 1627 | 286 |
| Double | 66.46% | 93.16% | 1692 | 256 |
| Pyro | 48.09% | 33.09% | 510 | 2505 |
| Joint | 82.04% | 76.12% | 149 | 894 |
| App | 81.44% | 74.76% | 133 | 945 |
| Same 1:1 | 81.42% | 74.71% | 132 | 947 |
| Smoke x2 | 81.84% | 75.64% | 143 | 912 |
| No Smoke x2 | 80.87% | 73.50% | 119 | 992 |
| Smoke x4 | 82.13% | 76.26% | 149 | 889 |
| ABCD hard voting | 81.94% | 75.96% | 144 | 884 |
| All 15 soft voting, threshold 0.50 | 85.55% | 84.03% | 241 | 598 |
| D + Joint + Equal, threshold 0.50 | 83.92% | 80.13% | 190 | 744 |
| Selected ensemble, threshold 0.35 | 87.43% | 89.45% | 335 | 395 |

Individual A–D results are retained in the historical CSVs as component diagnostics, not separate deployment systems. ABCD voting deferred 21 entries, including 16 smoke entries (recall includes deferrals in denominator). The selected ensemble and historical D operate at different thresholds; an equal-threshold comparison is needed to isolate ensemble benefit.

The historical CSV files are uploaded. Soft-voting metrics above are transcribed from the user's execution log; the original probability CSVs and packaged final checkpoint are not yet uploaded. The legacy desktop app on main remains unchanged until the final checkpoint and app are supplied.

## Next phase
Weather context acquisition, geospatial metadata, and human-supervised decision support. Weather will not suppress a visual smoke alert. No automatic flight authorisation.
