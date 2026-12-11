# SVS-AI — final course presentation scope

**Title:** Forest Smoke Classification Using MobileNetV3-Small

**Proposed single research question (pending student approval):** How does training MobileNetV3-Small with additional smoke-image datasets affect false alarms and missed smoke?

**Scope:** binary image classification, transfer learning, evaluation and CPU demonstration. Environmental anomaly and satellite prediction are closed negative experiments, outside the course presentation. Ground/air hardware is context only; no flight demonstration required.

## Suggested 10 slides / 15 minutes
1. Title, author, supervisor, agenda (0:30).
2. Problem and research question (1:00).
3. CNN and transfer learning (1:30).
4. MobileNetV3-Small: feature extractor and binary classification head (2:00).
5. Boreal, Pyro-SDIS and D-Fire; smoke/no-smoke labels, training and evaluation separation (1:30).
6. Personal contribution: adapt pretrained classifier, change training data and class weights; describe two representative configurations, not all fifteen (1:30).
7. PyTorch code: preprocessing, feature extraction, two-class output, loss, inference (1:30).
8. Representative historical comparison on the same 4,306 D-Fire entries: M03 Boreal-only (54.48% accuracy, 1,759 false alarms, 201 missed smoke entries) versus M06 multi-source (85.11%, 152 false alarms, 489 misses). Training factors other than dataset also changed, and training/evaluation overlap is not ruled out. This is exploratory evidence, not an isolated causal comparison (2:00).
9. Live CPU image demo: smoke and smoke-free image, show D + Joint agreement; deployed policy is separate from historical single-model results (2:00).
10. Conclusion, limitations, references (1:30).

Total 15 minutes. No claim of embedded hardware benchmark, calibrated smoke probability or proven independent generalization.

## Submission checklist from course assignment
Word research report, PowerPoint, source code, dataset links, pip freeze requirements, conda environment, bibliography; submit cloud-storage link to Campus Virtual, week 14. Indicative report 20 pages across eight rubric sections.
