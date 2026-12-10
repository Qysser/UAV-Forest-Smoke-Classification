# Project author: Abdul Mohaimen Raad
"""Desktop interface for classifying a single forest photograph on the CPU."""
from functools import lru_cache
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import torch
from PIL import Image, ImageTk
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

APP_DIR = Path(__file__).resolve().parent
CHECKPOINT = APP_DIR / "models" / "smoke_new_photos.pt"


@lru_cache(maxsize=4)
def load_model(checkpoint=CHECKPOINT):
    """Load the saved CPU model once and reuse it for each photo."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classes = saved["classes"]
    if len(classes) != 2 or set(classes) != {"smoke", "no_smoke"}:
        raise ValueError("Expected smoke and no_smoke checkpoint classes")

    # Rebuild the two-class output layer used in training.
    model = mobilenet_v3_small(weights=None)
    feature_count = model.classifier[0].in_features
    model.classifier = nn.Linear(feature_count, len(classes))

    # Restore the learned weights and switch to prediction mode.
    model.load_state_dict(saved["model_state"])
    model.eval()

    # Apply the same image preparation as in training.
    prepare = MobileNet_V3_Small_Weights[saved["preprocessing"]].transforms()
    return model, prepare, classes


def predict_image(path, checkpoint=CHECKPOINT):
    """Return the class with the higher score for one photograph."""
    model, prepare, classes = load_model(checkpoint)

    with Image.open(path) as photo:
        image = prepare(photo.convert("RGB")).unsqueeze(0)

    with torch.inference_mode():
        scores = model(image)
        index = scores.argmax(dim=1).item()

    return classes[index]


def main():
    window = tk.Tk()
    window.title("Forest Guard | Forest image analysis")
    window.geometry("900x650")
    window.minsize(720, 600)
    window.configure(bg="white")
    navy, ink, green = "#071655", "#183342", "#147a64"
    header = tk.Frame(window, bg=navy, height=84)
    header.pack(fill="x")
    header.pack_propagate(False)
    logo = tk.PhotoImage(file=str(APP_DIR / "assets" / "upt.png"))
    tk.Label(header, image=logo, bg=navy, bd=0).place(x=34, rely=.5, anchor="w")
    tk.Label(header, text="Forest Guard", bg=navy, fg="white", font=("Segoe UI", 18, "bold")).place(relx=.5, rely=.5, anchor="center")
    tk.Label(header, text="FOREST SMOKE DETECTION", bg=navy, fg="white", font=("Segoe UI", 8)).place(relx=.96, rely=.5, anchor="e")

    panel = tk.Frame(window, bg="white", padx=42, pady=14)
    panel.pack(fill="both", expand=True)
    tk.Label(panel, text="Forest image analysis", bg="white", fg=ink, font=("Segoe UI", 20, "bold")).pack(anchor="w", pady=(0,12))
    card = tk.Frame(panel, bg="white", highlightthickness=1, highlightbackground="#d8e0de", padx=18, pady=12)
    card.pack(fill="both", expand=True)
    preview = tk.Label(card, text="Your forest image will appear here", bg="#f5f9fa", fg=ink, font=("Segoe UI", 13))
    preview.pack(fill="both", expand=True)
    filename = tk.StringVar(value="JPG, PNG or WebP")
    status = tk.StringVar(value="Choose an image to begin")
    progress = tk.StringVar(value="0%")
    selected = None
    results = Queue()

    def choose():
        nonlocal selected
        path = filedialog.askopenfilename(parent=window, filetypes=[("Images", "*.jpg *.jpeg *.png *.webp")])
        if not path:
            return
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((max(1, preview.winfo_width()-6), max(1, preview.winfo_height()-6)))
                photo = ImageTk.PhotoImage(image)
        except OSError as error:
            messagebox.showerror("Image error", str(error), parent=window)
            return
        selected = path
        preview.configure(image=photo, text="")
        preview.image = photo
        filename.set(Path(path).name)
        status.set("Ready to analyse")
        bar.configure(mode="determinate", value=0)
        progress.set("0%")
        analyse_button.configure(state="normal")

    # Run inference in a worker so the window can still update the progress bar.
    def worker(path):
        try:
            results.put((predict_image(path), None))
        except Exception as error:
            results.put((None, str(error)))

    def finish():
        try:
            label, error = results.get_nowait()
        except Empty:
            window.after(50, finish)
            return
        bar.stop()
        bar.configure(mode="determinate", value=0 if error else 100)
        progress.set("0%" if error else "100%")
        choose_button.configure(state="normal")
        analyse_button.configure(state="normal")
        if error:
            status.set("Analysis failed")
            messagebox.showerror("Analysis error", error, parent=window)
        else:
            status.set({"smoke": "Smoke detected", "no_smoke": "No smoke detected"}.get(label, str(label)))

    def analyse():
        choose_button.configure(state="disabled")
        analyse_button.configure(state="disabled")
        status.set("Analysing image…")
        progress.set("")
        bar.configure(mode="indeterminate")
        bar.start(12)
        Thread(target=worker, args=(selected,), daemon=True).start()
        window.after(50, finish)

    choose_button = ttk.Button(card, text="Choose image", command=choose)
    choose_button.pack(pady=(10, 3))
    tk.Label(card, textvariable=filename, bg="white", fg="#526774").pack()
    analyse_button = tk.Button(panel, text="Analyse image", width=23, pady=7, bg=green, fg="white", activebackground="#106550", activeforeground="white", relief="flat", state="disabled", command=analyse)
    analyse_button.pack(pady=12)
    legend = tk.Frame(panel, bg="white")
    legend.pack(fill="x")
    tk.Label(legend, text="Analysis progress", bg="white", fg=ink).pack(side="left")
    tk.Label(legend, textvariable=progress, bg="white", fg=ink).pack(side="right")
    bar = ttk.Progressbar(panel, maximum=100)
    bar.pack(fill="x", pady=4)
    tk.Label(panel, textvariable=status, font=("Segoe UI", 13, "bold"), bg="white", fg=ink).pack()
    window.mainloop()


if __name__ == "__main__":
    main()
