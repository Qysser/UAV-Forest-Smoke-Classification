# SVS-AI — final course presentation scope

**Title:** Forest Smoke Classification Using MobileNetV3-Small

**Single research question:** Can a lightweight MobileNetV3-Small neural network effectively distinguish smoke from smoke-free forest images?

**Scope:** binary image classification, transfer learning, evaluation and CPU demonstration. Environmental anomaly and satellite prediction are closed negative experiments, outside the course presentation. Ground/air hardware is context only; no flight demonstration required.

## Suggested 10 slides / 15 minutes
1. Title, author, supervisor, agenda (0:30).
2. Problem and research question (1:00).
3. CNN and transfer learning (1:30).
4. MobileNetV3-Small: feature extractor and binary classification head (2:00).
5. Boreal, Pyro-SDIS and D-Fire; smoke/no-smoke labels, training and evaluation separation (1:30).
6. Personal contribution: adapt pretrained classifier, change training data and class weights; describe two representative configurations, not all fifteen (1:30).
7. PyTorch code: preprocessing, feature extraction, two-class output, loss, inference (1:30).
8. Results on the same pooled 5,808 evaluation entries: M01 accuracy 65.56%, M06 82.04%; D 82.27%; exploratory, overlapping entries and possible training overlap. More accuracy can mean lower recall. Show two representative rows only (2:00).
9. Live CPU image demo: smoke and smoke-free image, show D + Joint agreement; deployed policy is separate from historical single-model results (2:00).
10. Conclusion, limitations, references (1:30).

Total 15 minutes. No claim of embedded hardware benchmark, calibrated smoke probability or proven independent generalization.

## Submission checklist from course assignment
Word research report, PowerPoint, source code, dataset links, pip freeze requirements, conda environment, bibliography; submit cloud-storage link to Campus Virtual, week 14. Indicative report 20 pages across eight rubric sections.
