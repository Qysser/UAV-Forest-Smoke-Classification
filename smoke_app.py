from pathlib import Path
import subprocess
import sys

# نحدد مكان بيئة المشروع بجانب ملف الواجهة.
project_env = Path(__file__).resolve().parent / ".venv"

# إذا زر Run اختار بايثون ثاني، نفتح الواجهة ببايثون المشروع.
if Path(sys.prefix).resolve() != project_env.resolve():
    project_python = project_env / "Scripts" / "python.exe"
    result = subprocess.run([str(project_python), str(Path(__file__).resolve())])
    sys.exit(result.returncode)


from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import torch
from PIL import Image, ImageTk
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


# نبدأ من المجلد الموجود فيه هذا السكربت، حتى يعمل المسار من داخل VS Code أيضًا.
PROJECT = Path(__file__).resolve().parent

# هذا مسار النموذج الجديد الذي ظهر في سجلّ تجربتك الناجحة.
CHECKPOINT = (
    PROJECT
    / "experiments"
    / "new_photos_20261204_143540_130528"
    / "smoke_new_photos.pt"
)


@lru_cache(maxsize=1)
def load_model():
    """نحمّل النموذج مرة واحدة ونستخدمه لكل الصور التالية."""
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    classes = saved["classes"]

    # نبني نفس بنية الشبكة التي استُخدمت أثناء التدريب.
    model = mobilenet_v3_small(weights=None)
    feature_count = model.classifier[0].in_features
    model.classifier = nn.Linear(feature_count, len(classes))

    # نضع الأوزان المدرّبة داخل الشبكة ونجهّزها للتنبؤ.
    model.load_state_dict(saved["model_state"])
    model.eval()

    # نسترجع نفس طريقة تجهيز الصور المستخدمة مع النموذج المحفوظ.
    prepare = MobileNet_V3_Small_Weights[saved["preprocessing"]].transforms()
    return model, prepare, classes


def predict_image(path):
    """تستلم مسار صورة وترجع اسم الفئة: smoke أو no_smoke."""
    model, prepare, classes = load_model()

    with Image.open(path) as photo:
        image = prepare(photo.convert("RGB")).unsqueeze(0)

    with torch.inference_mode():
        scores = model(image)                 # نحسب درجتي الصورة.
        index = scores.argmax(dim=1).item()   # نختار موقع الدرجة الأعلى.

    return classes[index]



from queue import Empty, Queue
from threading import Thread

UPT_LOGO = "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"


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
    logo = tk.PhotoImage(data=UPT_LOGO)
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
