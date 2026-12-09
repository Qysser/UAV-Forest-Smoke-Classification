"""Classify one aerial photograph using the saved pilot model."""
import argparse
from pathlib import Path

from PIL import Image
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    checkpoint = Path(__file__).resolve().parents[1] / "models" / "smoke_pilot_model.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = mobilenet_v3_small(weights=None)
    classes = saved["classes"]
    model.classifier = nn.Linear(model.classifier[0].in_features, len(classes))
    model.load_state_dict(saved["model_state"])
    model.eval()
    transform = MobileNet_V3_Small_Weights[saved["preprocessing"]].transforms()
    with Image.open(args.image) as photo:
        batch = transform(photo.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        index = model(batch).argmax(dim=1).item()
    print(classes[index])


if __name__ == "__main__":
    main()
