from pathlib import Path  # نتعامل مع أسماء الملفات والمجلدات ومساراتها.
import subprocess  # نستخدمها لتشغيل الملف ببايثون المشروع عند الحاجة.
import sys  # نعرف منها أي نسخة Python تشغّل الملف حاليًا.

script = Path(__file__).resolve()  # المسار الكامل لهذا الملف: predict_photo.py.
project = script.parent  # المجلد الذي يحتوي الملف، وهو عندك smoke_pilot.
venv = project / ".venv"  # مجلد بيئة Python الخاصة بالمشروع.
python_exe = venv / "Scripts" / "python.exe"  # برنامج Python الذي نجح معك بالـTerminal.

if Path(sys.prefix).resolve() != venv.resolve():  # هل زر Run اختار بيئة ثانية؟
    if not python_exe.is_file():  # نتأكد أن بايثون المشروع موجود قبل تشغيله.
        raise SystemExit(f"Project Python not found: {python_exe}")  # نعرض المسار المفقود.
    result = subprocess.run([str(python_exe), str(script)])  # نشغّل نفس الملف ببايثون المشروع.
    sys.exit(result.returncode)  # ننهي التشغيل الأول حتى لا تفتح نافذة الصور مرتين.

from tkinter import Tk, filedialog  # أدوات نافذة اختيار الصورة.
import torch  # المكتبة التي تحمّل النموذج وتجري الحسابات.
from PIL import Image  # أداة فتح الصورة وقراءة ألوانها.
from torch import nn  # نحتاجها لبناء طبقة التصنيف الأخيرة.
from torchvision.models import mobilenet_v3_small  # تصميم شبكة MobileNetV3-Small.
from torchvision.models import MobileNet_V3_Small_Weights  # منها نأخذ طريقة تجهيز الصورة.

print("Choose a forest image...", flush=True)  # نعرض رسالة حتى تعرف أن البرنامج ينتظر اختيارك.
window = Tk()  # ننشئ نافذة أساسية يرتبط بها مربع اختيار الملف.
window.withdraw()  # نخفي النافذة الفارغة حتى يظهر لك مربع الاختيار فقط.
window.attributes("-topmost", True)  # نطلب من ويندوز إظهار النافذة في المقدمة.
path = filedialog.askopenfilename(  # يفتح مستعرض الملفات ويحفظ مسار الصورة التي تختارها.
    parent=window,  # نربط مربع الاختيار بالنافذة التي أنشأناها.
    title="Choose a forest image",  # العنوان الذي يظهر أعلى نافذة الاختيار.
    filetypes=[("Images", "*.jpg *.jpeg *.png *.webp")],  # صيغ الصور المعروضة.
)
window.destroy()  # نغلق النافذة بعد اختيار الصورة أو الضغط على إلغاء.

if not path:  # إذا ضغطت Cancel، يكون مسار الصورة فارغًا.
    print("No image selected.")  # نوضّح سبب انتهاء البرنامج.
    sys.exit(0)  # ننهي التشغيل بصورة طبيعية.

checkpoint = project / "experiments" / "new_photos_20261204_143540_130528" / "smoke_new_photos.pt"
print("Model:", checkpoint.name, flush=True)  # نحدد ملف نموذج الـPilot بجانب هذا السكربت.
saved = torch.load(checkpoint, map_location="cpu", weights_only=True)  # نقرأ بيانات النموذج على المعالج.
classes = saved["classes"]  # نقرأ أسماء الفئات بترتيبها المحفوظ: no_smoke ثم smoke.

model = mobilenet_v3_small(weights=None)  # نبني شكل الشبكة، وبعد قليل نملؤها بأوزانك المحفوظة.
feature_count = model.classifier[0].in_features  # نقرأ عدد الأرقام التي تصل للمصنّف، وهو 576 هنا.
model.classifier = nn.Linear(feature_count, len(classes))  # نركّب طبقة تستلم 576 رقمًا وتعطي درجتين.
model.load_state_dict(saved["model_state"])  # نضع الأوزان المحفوظة في الشبكة، بما فيها طبقتك المدرّبة.
model.eval()  # نضبط الشبكة على وضع التنبؤ.

weights = MobileNet_V3_Small_Weights[saved["preprocessing"]]  # نحدد إعداد التجهيز المسجّل وقت التدريب.
prepare = weights.transforms()  # نجهّز خطوات تغيير حجم الصورة وتهيئة قيم ألوانها.
with Image.open(path) as photo:  # نفتح الصورة التي اخترتها، وتُغلَق تلقائيًا بعد قراءتها.
    rgb_photo = photo.convert("RGB")  # نمثّل كل نقطة في الصورة بالأحمر والأخضر والأزرق.
    image = prepare(rgb_photo).unsqueeze(0)  # نجهّز الصورة ونضعها في دفعة تحتوي على صورة واحدة.

with torch.inference_mode():  # نطلب حساب التنبؤ فقط، بدون حسابات التدريب.
    scores = model(image)  # هنا تحلّل الشبكة الصورة فعليًا وتُرجع درجة لكل فئة.
    index = scores.argmax(dim=1).item()  # نأخذ موقع أعلى درجة: 0 أو 1.
    prediction = classes[index]  # نحوّل الموقع إلى اسم الفئة: no_smoke أو smoke.

print("Selected image:", Path(path).name)  # نطبع اسم الصورة التي حلّلناها.
print("Prediction:", prediction)  # نطبع التصنيف الذي اختاره النموذج