# Academic release status — 26 December 2026

**Registered topic:** False Alarm Reduction in CNN-Based Forest Smoke Classification Using MobileNetV3-Small  
**Author:** Abdul Mohaimen Raad  
**Scope:** Embedded, Smart Vehicle Systems: AI Foundations, UPT.

The existing research phase is frozen for the course. No model was retrained. The prototype, class-weight experiments, cross-dataset training and ensemble comparisons provide sufficient material for the course report and demonstration; they do not establish independent field performance.

## Research and deployment
- Karkkila: class weight 16.43 reduced false alarms from 28 to 15 (37 negative references), with misses increasing from 1 to 2 (1,095 positive references).
- D-Fire: weighted Boreal to joint fine-tuning, 54.48% to 85.11% accuracy on the recorded 4,306 entries; several training factors changed.
- E04: exploratory weighted soft voting, 87.43% accuracy across 5,808 pooled entries, 335 false alarms and 395 misses. The pooled files contain 1,664 cross-collection overlapping hashes. This is not a new independent test.
- The integrated desktop V1.5.0 default is D + Joint agreement at threshold 0.50; disagreement requests human review. The public legacy standalone app uses M07. E04 is not the final default.
- Retrospective replay of D + Joint on the two published hard-prediction CSVs at [634c523](https://github.com/Qysser/UAV-Forest-Smoke-Classification/tree/634c5233e16edc5f6aa6374a90ee9e46d1ce5d2e/research/evidence/2026-12-11/historical): TP 2,850, TN 1,913, FP 149, FN 879, human review 17 (15 smoke / 2 clear). All-entry accuracy 82.01%, automatic-only accuracy 82.25%, coverage 99.71%. Exact threshold ties may differ from stored hard labels. No new image inference was performed. D + Joint reduces automatic false alarms relative to E04 but misses more smoke.
- [Integrated default implementation](https://github.com/Qysser/Forest-Monitor-Ground-Air/commit/b2a3ce0e6f588747346d843b0358a5f7107017d5).

## Release checklist
- [x] Academic report revised privately, with deployment/evidence caveats; not published.
- [x] Scientific slide content reviewed against the 20-slide guideline; design remains with the author.
- [x] Windows x64 automatic first-run setup package and optional portable build kit prepared privately using unchanged grouped checkpoint (SHA-256 `3df413f531dd104990dffb52888c096edab5661843d59d9a4c3b7e0424750490`).
- [x] Author's Windows PC: automatic library installation completed (pip reported no broken requirements); author confirmed the app worked, and supplied the running interface and Explorer screenshots on 26 December 2026.
- [ ] Test the primary one-click setup on clean Windows without Python: automatically obtain Python and CPU packages, run functional tests, then reopen offline. No manual dependency installation required. Portable build remains optional.
- [ ] Create course Conda environment; run actual pip freeze and verify inference.
- [x] Capture the actual academic application's initial interface and create an annotated Windows start guide. A screenshot of an analysed image and associated test outputs remain to be recorded if needed for presentation.
- [x] Publish the exact author-tested academic Windows package at [academic-v1.0.0](https://github.com/Qysser/UAV-Forest-Smoke-Classification/releases/tag/academic-v1.0.0) on the author's request. Release asset digest verified as `f4c1db3d61c11709d642962bed574340b715ad720314f45b96bcb88231234a86`.
- [ ] Complete formal third-party licensing review before broader redistribution beyond the academic demonstration; training images and dependency binaries are not packaged.
- [ ] Submit the required course files and links via Campus Virtual.

Weather, historical fire data fusion, Coral acceleration and autonomous mission integration remain future work, not course deliverables. The standalone academic ZIP is available as a public release asset; the private report remains unpublished.

## Windows quick-start screenshots

[Annotated start guide](../docs/figures/academic-windows-start-guide.webp) · [Actual application interface](../docs/figures/academic-windows-interface.webp). See the [README quick start](../README.md#academic-edition--windows-quick-start) for instructions.

## 30 December 2026 update

The aircraft integration work reached a [partial outdoor acquisition milestone](https://github.com/Qysser/Forest-Monitor-Ground-Air/blob/f995c7c488422178d347262ef912a8204ffa6ec7/evidence/field-trial-2026-12-30/README.md); this is separate from the course's locked visual model evaluation and does not establish independent field classification accuracy. No model changed. The author's academic focus now moves to the report and presentation. The successful Windows Academic Edition uses a private .venv with automated dependency installation; document the actual Python environment and dependency versions. The existing Conda checklist item remains conditional on explicit course requirements (no Conda run is claimed). The clean-install and standalone inference evidence gaps remain open, as do dataset overlap audit and independent smoke/no-smoke field testing. Future onboard inference and multimodal fusion are not current deliverables.
