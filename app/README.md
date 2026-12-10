# Run the current desktop app

**Abdul Mohaimen Raad** · [Project home](../README.md) · [Development history](../DEVELOPMENT.md)

[Download the current version as a ZIP](https://github.com/Qysser/UAV-Forest-Smoke-Classification/archive/refs/heads/main.zip) and extract it. In VS Code, open the extracted folder containing `smoke_app.py` and the `app` folder. Open **Terminal → New Terminal**.

### First run on Windows

Use Python 3.12. Run these commands from the extracted project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 pillow --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe .\smoke_app.py
```

For later runs, use the last command. If the project environment is already set up, you can also open the root [smoke_app.py](../smoke_app.py) in VS Code and press **Run**.

### Try two photos

1. Click **Choose image** and select a JPG, PNG or WebP photo.
2. Click **Analyse image**. Watch the progress bar and read the prediction.
3. Repeat with a photo from the other class. Keep the two examples available for the demonstration.

```mermaid
flowchart LR
    I["Select image"] --> P["Preview"]
    P --> A["Analyse on CPU"]
    A --> R["Smoke or no smoke"]
```

The [app source](smoke_app.py) loads the included [checkpoint](models/smoke_new_photos.pt). Image analysis runs locally, and the demo uses a single model.
