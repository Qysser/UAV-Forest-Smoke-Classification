# Project author: Abdul Mohaimen Raad
"""Start the desktop demo from the project root (or press Run in VS Code)."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    # Prefer the project's Python when VS Code starts a different interpreter.
    venv = Path(__file__).resolve().parent / ".venv"
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if python.is_file() and Path(sys.prefix).resolve() != venv:
        sys.exit(subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]]))

from app.smoke_app import load_model, main, predict_image

if __name__ == "__main__":
    main()
