"""Train Boreal classifiers and evaluate them on the held-out Karkkila site."""
import argparse
import csv
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

research = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=research.parent.parent / "smoke_dataset")
parser.add_argument("--output", type=Path, help="New directory for this run")
parser.add_argument("--double-weight", action="store_true", help="Run the follow-up with twice the smoke-free weight")
args = parser.parse_args()
DATA = args.data
CLASSES = ["no_smoke", "smoke"]
SITES = ("evo", "heinola", "karkkila", "ruokolahti")
EXCLUDE = {
    "evoDJI_0001_frame23",
    "karkkila_DJI_0004_frame132",
    "ruokolahti_DJI_0087_frame46",
    "ruokolahti_DJI_0087_frame249",
    "ruokolahti_DJI_0087_frame259",
}

def index_files(extension):
    found = {}
    for path in DATA.rglob(extension):
        if not re.fullmatch(r".+_frame\d+", path.stem, re.I):
            continue
        if path.stem in found:
            raise SystemExit(f"Duplicate file name: {path.name}. Check the extracted folders.")
        found[path.stem] = path
    return found

print("1/4 Checking images and labels...", flush=True)
photos = index_files("*.jpg")
labels = index_files("*.txt")
if len(photos) != 4954 or photos.keys() != labels.keys():
    raise SystemExit(
        f"Found {len(photos)} JPGs and {len(labels)} labels. "
        f"Expected 4954 matching pairs under {DATA}. Check extraction and the DATA path."
    )

records = []
for name in sorted(photos.keys() - EXCLUDE):
    site = next((s for s in SITES if name.lower().startswith(s)), None)
    if site is None:
        raise SystemExit(f"Unrecognised site: {name}")
    label = int(bool(labels[name].read_text(encoding="utf-8-sig").strip()))
    split = "test" if site == "karkkila" else "train"
    records.append((photos[name], label, split))

counts = Counter((split, label) for _, label, split in records)
for split in ("train", "test"):
    print(f"{split}: no_smoke={counts[split, 0]}, smoke={counts[split, 1]}")
    if min(counts[split, 0], counts[split, 1]) == 0:
        raise SystemExit(f"Missing class in {split}")

out = args.output or research / "runs" / datetime.now().strftime("boreal_%Y%m%d_%H%M%S_%f")
out.mkdir(parents=True)
with (out / "image_split.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "reference", "split"])
    writer.writerows((p.name, CLASSES[y], split) for p, y, split in records)

print("2/4 Extracting image features on CPU...", flush=True)
weights = MobileNet_V3_Small_Weights.DEFAULT
prepare = weights.transforms()
model = mobilenet_v3_small(weights=weights).eval()
width = model.classifier[0].in_features
model.classifier = nn.Identity()
features = defaultdict(list)
targets = defaultdict(list)
test_names = []

with torch.no_grad():
    for start in range(0, len(records), 8):
        batch = records[start:start + 8]
        images = []
        for path, _, _ in batch:
            with Image.open(path) as photo:
                images.append(prepare(photo.convert("RGB")))
        vectors = model(torch.stack(images))
        for vector, (path, label, split) in zip(vectors, batch):
            features[split].append(vector)
            targets[split].append(label)
            if split == "test":
                test_names.append(path.name)
        done = start + len(batch)
        if done % 200 == 0 or done == len(records):
            print(f"Images processed: {done}/{len(records)}", flush=True)

x_train = torch.stack(features["train"])
y_train = torch.tensor(targets["train"])
x_test = torch.stack(features["test"])
y_test = torch.tensor(targets["test"])

print("3/4 Training the output layer for each weighting...", flush=True)
ratio = counts["train", 1] / counts["train", 0]
results = []
predictions = {}
# Give a smoke-free example more influence when that class is rare.
settings = [("double_weight", 2 * ratio)] if args.double_weight else [("equal", 1.0), ("weighted", ratio)]
for version, clear_weight in settings:
    torch.manual_seed(42)
    head = nn.Linear(width, 2)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([clear_weight, 1.0]))
    for epoch in range(50):
        optimizer.zero_grad()
        loss = loss_fn(head(x_train), y_train)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        pred = head(x_test).argmax(dim=1)
    false_alarms = ((pred == 1) & (y_test == 0)).sum().item()
    misses = ((pred == 0) & (y_test == 1)).sum().item()
    clear_total = counts["test", 0]
    smoke_total = counts["test", 1]
    results.append([version, clear_weight, false_alarms, clear_total,
                    false_alarms / clear_total, misses, smoke_total, misses / smoke_total])
    predictions[version] = pred.tolist()

    model.classifier = head
    torch.save({
        "model_state": model.state_dict(),
        "classes": CLASSES,
        "architecture": "mobilenet_v3_small_linear_head",
        "preprocessing": weights.name,
        "no_smoke_weight": clear_weight,
    }, out / f"smoke_{version}.pt")

print("4/4 Results on Karkkila", flush=True)
with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "no_smoke_weight", "false_alarms", "clear_images",
                     "false_alarm_rate", "missed_smoke", "smoke_images", "miss_rate"])
    writer.writerows(results)
for name, weight, fa, clear, far, miss, smoke, mr in results:
    print(f"{name}: false alarms {fa}/{clear} ({far:.1%}), "
          f"missed smoke {miss}/{smoke} ({mr:.1%})")

with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "reference", *predictions])
    for i, name in enumerate(test_names):
        labels = [CLASSES[values[i]] for values in predictions.values()]
        writer.writerow([name, CLASSES[y_test[i].item()], *labels])
print("Saved to:", out.resolve())
