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


def main():
    # ننشئ نافذة التطبيق ونضع العناصر داخلها من الأعلى إلى الأسفل.
    window = tk.Tk()
    window.title("Forest Smoke Classification")
    window.geometry("760x640")

    panel = ttk.Frame(window, padding=16)
    panel.pack(fill="both", expand=True)

    result = tk.StringVar(value="Select an image to start.")

    def choose_image():
        # هذا الجزء يشتغل كل مرة تضغط زر اختيار الصورة.
        path = filedialog.askopenfilename(
            parent=window,
            title="Choose a forest image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp")],
        )
        if not path:
            return

        # نمسح النتيجة السابقة حتى يبقى كل جواب مرتبطًا بصورته.
        preview.configure(image="", text="")
        preview.image = None
        filename.configure(text=Path(path).name)
        result.set("Analysing image...")
        window.update_idletasks()

        try:
            # نصغّر نسخة للعرض حتى تدخل الصورة داخل النافذة.
            with Image.open(path) as photo:
                display_image = photo.convert("RGB")
                display_image.thumbnail((680, 420))
                display_photo = ImageTk.PhotoImage(display_image)

            preview.configure(image=display_photo)
            preview.image = display_photo  # نحتفظ بالصورة حتى تبقى ظاهرة.
            window.update_idletasks()

            # نمرّر مسار الصورة الأصلية إلى دالة التصنيف.
            prediction = predict_image(path)
            result.set(f"Prediction: {prediction}")

        except Exception as error:
            result.set("Could not classify this image.")
            messagebox.showerror("Classification error", str(error), parent=window)

    # الزر يرتبط بالدالة أعلاه. الضغطة الواحدة تبدأ دورة اختيار وتحليل.
    ttk.Button(panel, text="Choose image", command=choose_image).pack(pady=6)

    filename = ttk.Label(panel, text="")
    filename.pack()

    preview = ttk.Label(panel, anchor="center")
    preview.pack(fill="both", expand=True, pady=8)

    ttk.Label(panel, textvariable=result, font=("Segoe UI", 18, "bold")).pack()
    ttk.Label(panel, text=f"Model: {CHECKPOINT.name}").pack(pady=6)

    window.mainloop()  # تبقى النافذة مفتوحة وتنتظر ضغطاتك.


if __name__ == "__main__":
    main()