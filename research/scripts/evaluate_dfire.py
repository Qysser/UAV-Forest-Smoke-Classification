"""Evaluate one saved classifier on the D-Fire test images."""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

research = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=research.parent.parent / "dfire_test")
parser.add_argument("--checkpoint", type=Path, default=research / "models" / "smoke_weighted.pt")
parser.add_argument("--output", type=Path, help="New directory for the per-image predictions")
args = parser.parse_args()
data = args.data
checkpoint = args.checkpoint

if not data.is_dir():
    raise SystemExit(f"Dataset folder not found: {data}")
if not checkpoint.is_file():
    raise SystemExit(f"Model not found: {checkpoint}")

# Read class numbers from this download's YAML.
# A nonempty label can mean fire alone, so check specifically for smoke.
mappings = []
for path in sorted(data.rglob("*")):
    if path.suffix.lower() not in {".yaml", ".yml"}:
        continue
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        continue
    names = config.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if isinstance(names, dict):
        mapping = {int(k): str(v).strip().lower() for k, v in names.items()}
        if "smoke" in mapping.values() and mapping not in mappings:
            mappings.append(mapping)

if len(mappings) != 1:
    raise SystemExit("Could not verify a unique smoke class. Check the dataset YAML.")
mapping = mappings[0]
smoke_ids = {k for k, name in mapping.items() if name == "smoke"}
print("Dataset classes:", mapping, flush=True)

# Support both test/images and images/test folder layouts.
extensions = {".jpg", ".jpeg", ".png", ".webp"}
pairs = []
for photo in sorted(data.rglob("*")):
    if photo.suffix.lower() not in extensions:
        continue
    parts = list(photo.relative_to(data).parts)
    folders = [part.lower() for part in parts[:-1]]
    if "test" not in folders or "images" not in folders:
        continue
    parts[folders.index("images")] = "labels"
    label = data.joinpath(*parts).with_suffix(".txt")
    pairs.append((photo, label))

if not pairs:
    raise SystemExit("No test images found. Check that the ZIP is fully extracted under dfire_test.")

saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
classes = saved["classes"]
model = mobilenet_v3_small(weights=None)
model.classifier = nn.Linear(model.classifier[0].in_features, len(classes))
model.load_state_dict(saved["model_state"])
model.eval()
prepare = MobileNet_V3_Small_Weights[saved["preprocessing"]].transforms()

print("Model:", checkpoint.name, flush=True)
print("Test images found:", len(pairs), flush=True)
counts = Counter()
rows = []
skipped = Counter()

with torch.inference_mode():
    for i, (photo, label) in enumerate(pairs, 1):
        if not label.is_file():
            skipped["missing_label"] += 1
            rows.append((photo.relative_to(data).as_posix(), "", "", "missing_label"))
        else:
            try:
                lines = label.read_text(encoding="utf-8-sig").splitlines()
                ids = {int(line.split()[0]) for line in lines if line.strip()}
                if not ids.issubset(mapping):
                    raise ValueError("unknown class")
                truth = "smoke" if ids & smoke_ids else "no_smoke"
                with Image.open(photo) as im:
                    image = prepare(im.convert("RGB")).unsqueeze(0)
            except (ValueError, OSError) as exc:
                skipped["invalid_file"] += 1
                rows.append((photo.relative_to(data).as_posix(), "", "", str(exc)))
            else:
                prediction = classes[model(image).argmax(1).item()]
                counts[truth, prediction] += 1
                rows.append((photo.relative_to(data).as_posix(), truth, prediction, "ok"))
        if i % 200 == 0:
            print(f"Checked {i}/{len(pairs)}", flush=True)

out = args.output or research / "runs" / datetime.now().strftime("dfire_%Y%m%d_%H%M%S_%f")
out.mkdir(parents=True)
with (out / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "reference", "prediction", "status"])
    writer.writerows(rows)

false_alarms = counts["no_smoke", "smoke"]
missed = counts["smoke", "no_smoke"]
clear_total = false_alarms + counts["no_smoke", "no_smoke"]
smoke_total = missed + counts["smoke", "smoke"]

def result(errors, total):
    return f"{errors}/{total} ({100 * errors / total:.1f}%)" if total else "N/A (no verified images)"

print("\nD-Fire external test")
print("Evaluated:", clear_total + smoke_total, "of", len(pairs))
print("Skipped:", dict(skipped) if skipped else 0)
print("False alarms:", result(false_alarms, clear_total))
print("Missed smoke:", result(missed, smoke_total))
print("Saved to:", out)
