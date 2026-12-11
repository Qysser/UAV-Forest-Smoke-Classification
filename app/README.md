# Desktop visual classification application

1. Open the project folder on your laptop. If the Python dependencies are already installed, run `python smoke_app.py` from that folder.
2. Click **Choose image** and select a JPG, PNG or WebP photograph.
3. Click **Analyse image**. The window shows the photo and its predicted class. The progress bar shows when analysis finishes.

### First run on Windows

From the project folder, using Python 3.12 with Tkinter:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 pillow --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe smoke_app.py
```

The [interface and prediction code](smoke_app.py) loads [Local-Image Adapted Classifier (M07)](models/smoke_new_photos.pt) and runs it locally on the CPU. Picking a photo runs inference. Training and evaluation are explained in the [model comparisons](../research/README.md).

## Deployment candidate

The selected Three-Classifier Weighted Probability Ensemble (E04) is documented in the [model catalogue](../research/model-catalogue.md) and [unified evaluation](../research/evidence/2026-12-11/README.md). Its packaged checkpoint and updated GUI are not yet published; the setup above runs M07. The [weather module](context/README.md) is a separate prototype.
