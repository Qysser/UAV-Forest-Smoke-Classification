# UAV-Based Forest Smoke Verification and Inspection Mission Management

**Abdul Mohaimen Raad** · Politehnica University of Timișoara · Smart Vehicle Systems: AI Foundations · Embedded

The desktop app checks UAV photographs for visible smoke on a laptop. The project is under continuous development, with a four-model voting runner available on this branch.

| Where to start | What you will find |
|---|---|
| **[Run the current app](app/README.md)** | Windows setup, the included model, and a short demonstration. |
| **[Follow the development](DEVELOPMENT.md)** | How training changed from the pilot to the current model, measured results, and the next test. |
| **[Explore the next version](https://github.com/Qysser/UAV-Forest-Smoke-Classification/tree/development/majority-vote)** | Separate development branch for four-model voting. |
| **[See the evidence](research/README.md)** | Detailed comparisons, saved predictions, data sources and training scripts. |

## Current application

```mermaid
flowchart LR
    A["Choose a UAV photo"] --> B["Run one MobileNetV3-Small model locally"]
    B --> C["See the smoke prediction"]
```

[Download the current version as a ZIP](https://github.com/Qysser/UAV-Forest-Smoke-Classification/archive/refs/heads/main.zip), extract it, then follow the [setup guide](app/README.md). The desktop demo includes its saved model. Training datasets are only needed to repeat the experiments.

## Try four-model voting

Four variants give one vote each on the same photo. Three or four matching votes decide the label. A two–two split goes to human review. See the [voting and evaluation plan](DEVELOPMENT.md#next-four-model-vote).

[Download the voting branch](https://github.com/Qysser/UAV-Forest-Smoke-Classification/archive/refs/heads/development/majority-vote.zip). Extract it and open the folder containing `vote_smoke.py`. Use the same Python environment as the desktop app. The four variant checkpoints are in the personal experiment run folder printed after training. Select that folder and then a photo when prompted.

```powershell
python vote_smoke.py
```

To replay the votes without installing PyTorch, use `python vote_smoke.py --predictions "PATH/TO/predictions.csv"` with the personal experiment CSV. [First replay results](DEVELOPMENT.md#next-four-model-vote).

The separate flight platform handles aircraft readiness, battery, flight and return. The integration roadmap describes how inspection requests, weather checks, images and reports would connect. [Integration roadmap](research/fieldwork-roadmap.md) · [Flight platform](https://github.com/Qysser/Forest-Monitor-Ground-Air)

## Credit

Project author **Abdul Mohaimen Raad**. [Citation metadata](CITATION.cff).
