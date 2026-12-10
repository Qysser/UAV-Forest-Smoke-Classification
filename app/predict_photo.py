# Project author: Abdul Mohaimen Raad
"""Choose one photo and print its prediction using the desktop app's model."""
from pathlib import Path
import subprocess
import sys
from tkinter import Tk, filedialog


def main():
    venv = Path(__file__).resolve().parents[1] / ".venv"
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if python.is_file() and Path(sys.prefix).resolve() != venv:
        sys.exit(subprocess.call([str(python), str(Path(__file__).resolve())]))

    if __package__:
        from .smoke_app import CHECKPOINT, predict_image
    else:
        from smoke_app import CHECKPOINT, predict_image

    print("Choose a forest image...", flush=True)
    window = Tk()
    window.withdraw()
    window.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        parent=window, title="Choose a forest image",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.webp")],
    )
    window.destroy()
    if not path:
        print("No image selected.")
        return

    print("Model:", CHECKPOINT.name, flush=True)
    print("Selected image:", Path(path).name)
    print("Prediction:", predict_image(path))


if __name__ == "__main__":
    main()
