"""Choose a photo and try the classifier used in the class-weight study."""
from pathlib import Path
from tkinter import Tk, filedialog

import torch
from PIL import Image
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

research = Path(__file__).resolve().parents[1]
checkpoint = research / "models" / "smoke_weighted.pt"
saved = torch.load(checkpoint, map_location="cpu", weights_only=True)

classes = saved["classes"]
model = mobilenet_v3_small(weights=None)
model.classifier = nn.Linear(model.classifier[0].in_features, len(classes))
model.load_state_dict(saved["model_state"])
model.eval()
prepare = MobileNet_V3_Small_Weights[saved["preprocessing"]].transforms()

window = Tk()
window.withdraw()
window.attributes("-topmost", True)
path = filedialog.askopenfilename(
    parent=window,
    title="Choose a forest image",
    filetypes=[("Images", "*.jpg *.jpeg *.png *.webp"), ("All files", "*.*")]
)
window.destroy()
if not path:
    raise SystemExit("No image selected.")

with Image.open(path) as photo:
    image = prepare(photo.convert("RGB")).unsqueeze(0)
with torch.inference_mode():
    prediction = model(image).argmax(dim=1).item()

print("Model:", checkpoint.name)
print("Image:", Path(path).name)
print("Prediction:", classes[prediction])
