"""Fine-tune the weighted Boreal model on the combined Pyro-SDIS and D-Fire training sets."""
import csv
import io
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

research = Path(__file__).resolve().parents[1]
data = research.parent.parent / "dfire_test"
pyro = data / "Pyro-SDIS"
base = research / "models" / "smoke_weighted.pt"
old_csv = research / "evidence" / "dfire" / "predictions.csv"
run = research / "runs" / ("joint_finetune_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
run.mkdir(parents=True)
print("Experiment folder:", run, flush=True)

torch.manual_seed(42)
saved = torch.load(base, map_location="cpu", weights_only=True)
classes = list(saved["classes"])
assert set(classes) == {"smoke", "no_smoke"}
smoke = classes.index("smoke")
clear = classes.index("no_smoke")
prepare = MobileNet_V3_Small_Weights[saved["preprocessing"]].transforms()

with old_csv.open(encoding="utf-8-sig", newline="") as f:
    old = list(csv.DictReader(f))
assert len(old) == 4306 and len({r["image"] for r in old}) == 4306
assert all(r["reference"] in classes and r["weighted"] in classes for r in old)
external = [(data / r["image"], classes.index(r["reference"])) for r in old]
missing = next((p for p, _ in external if not p.is_file()), None)
if missing:
    raise SystemExit(f"D-Fire image moved: {missing}")

# Extract the embedded images once. Empty annotation means no smoke.
def extract(split, expected):
    records = []
    folder = run / "images" / split
    folder.mkdir(parents=True)
    for part in sorted(pyro.rglob(f"{split}-*.parquet")):
        print("Reading", part.name, flush=True)
        for batch in pq.ParquetFile(part).iter_batches(
            batch_size=32, columns=["image", "annotations"]
        ):
            for row in batch.to_pylist():
                ann = row["annotations"]
                if not isinstance(ann, str):
                    raise ValueError(f"Unexpected annotation in {part.name}: {ann!r}")
                lines = [line.split() for line in ann.splitlines() if line.strip()]
                if any(len(line) != 5 or line[0] != "0" for line in lines):
                    raise ValueError(f"Unexpected smoke annotation: {ann!r}")
                raw = row["image"]["bytes"]
                if not raw:
                    raise ValueError(f"Missing image bytes in {part.name}")
                path = folder / f"{len(records):06d}.img"
                path.write_bytes(raw)
                records.append((path, smoke if lines else clear))
    if len(records) != expected:
        raise ValueError(f"{split}: expected {expected} images, found {len(records)}")
    n = sum(label == smoke for _, label in records)
    print(f"{split}: smoke={n}, no_smoke={len(records)-n}", flush=True)
    return records

train = extract("train", 11249)
val = extract("val", 1129)

import hashlib
import random
import yaml

dfroot = data / "archive" / "data"
extensions = {".jpg", ".jpeg", ".png", ".webp"}

# Verify D-Fire class numbers using the YAML from the user's download.
maps = []
for path in (data / "archive").rglob("*"):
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
        if "smoke" in mapping.values() and mapping not in maps:
            maps.append(mapping)
if maps != [{0: "smoke", 1: "fire"}]:
    raise SystemExit(f"Unexpected D-Fire class mapping: {maps}")

def read_df(split):
    images = dfroot / split / "images"
    labels = dfroot / split / "labels"
    records = []
    for photo in sorted(images.rglob("*")):
        if photo.suffix.lower() not in extensions:
            continue
        label = labels / photo.relative_to(images).with_suffix(".txt")
        if not label.is_file():
            raise SystemExit(f"Missing annotation: {label}")
        ids = set()
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                fields = line.split()
                if len(fields) != 5 or fields[0] not in {"0", "1"}:
                    raise SystemExit(f"Unexpected annotation: {label}")
                ids.add(int(fields[0]))
        records.append((photo, smoke if 0 in ids else clear))
    return records

dftrain = read_df("train")
if len(dftrain) != 14122:
    raise SystemExit(f"Expected 14122 D-Fire training images; found {len(dftrain)}")

dfval = []
for split in ("valid", "val", "validation"):
    if (dfroot / split / "images").is_dir():
        dfval = read_df(split)
        if dfval:
            break

# If no validation folder was supplied, reserve 10% of each class.
if not dfval:
    rng = random.Random(42)
    remaining = []
    for cls in (clear, smoke):
        group = [row for row in dftrain if row[1] == cls]
        rng.shuffle(group)
        n = max(1, len(group) // 10)
        dfval.extend(group[:n])
        remaining.extend(group[n:])
    dftrain = remaining
    print("D-Fire validation: reserved 10% per class from train.", flush=True)

def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()

def keep_unique(records, seen):
    kept = []
    for path, label in records:
        key = digest(path)
        if key not in seen:
            seen.add(key)
            kept.append((path, label))
    return kept

print("Checking exact duplicates across test, validation and training...", flush=True)
seen = {digest(path) for path, _ in external}
val = keep_unique(val, seen)
dfval = keep_unique(dfval, seen)
train = keep_unique(train, seen)
dftrain = keep_unique(dftrain, seen)

for name, records in [
    ("Pyro train", train), ("D-Fire train", dftrain),
    ("Pyro validation", val), ("D-Fire validation", dfval),
]:
    pos = sum(y == smoke for _, y in records)
    neg = len(records) - pos
    print(f"{name}: smoke={pos}, no_smoke={neg}", flush=True)
    if min(pos, neg) == 0:
        raise SystemExit(f"Both classes are required in {name}")

train = train + dftrain


class Photos(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        path, label = self.records[i]
        with Image.open(path) as im:
            image = prepare(im.convert("RGB"))
        return image, label

def loader(records, shuffle=False):
    return DataLoader(Photos(records), batch_size=16, shuffle=shuffle, num_workers=0)

model = mobilenet_v3_small(weights=None)
model.classifier = nn.Linear(model.classifier[0].in_features, len(classes))
model.load_state_dict(saved["model_state"])
model.requires_grad_(False)
tail = model.features[-2:]
tail.requires_grad_(True)
model.classifier.requires_grad_(True)

def evaluate(records):
    model.eval()
    preds = []
    with torch.inference_mode():
        for images, _ in loader(records):
            preds.extend(model(images).argmax(1).tolist())
    labels = [label for _, label in records]
    negatives = labels.count(clear)
    positives = labels.count(smoke)
    fa = sum(y == clear and p == smoke for y, p in zip(labels, preds))
    miss = sum(y == smoke and p == clear for y, p in zip(labels, preds))
    print(f"False alarms {fa}/{negatives} | Missed smoke {miss}/{positives}", flush=True)
    return (fa / negatives + miss / positives) / 2, preds

print("Original model on both validation sets:", flush=True)

def joint_validation():
    print("  Pyro-SDIS:", flush=True)
    pyro_score, _ = evaluate(val)
    print("  D-Fire validation:", flush=True)
    df_score, _ = evaluate(dfval)
    return (pyro_score + df_score) / 2

baseline_score = joint_validation()
best = baseline_score
best_epoch = 0
new_path = run / "smoke_joint_finetuned.pt"

# Weight the classes using the combined training split after duplicate removal.
counts = torch.bincount(torch.tensor([y for _, y in train]), minlength=2).float()
if counts.min() == 0:
    raise ValueError("A training class is missing")
class_weights = len(train) / (2 * counts)
print("Joint training weights:", dict(zip(classes, class_weights.tolist())), flush=True)
loss_fn = nn.CrossEntropyLoss(weight=class_weights)
opt = torch.optim.AdamW([
    {"params": tail.parameters(), "lr": 0.00003},
    {"params": model.classifier.parameters(), "lr": 0.0001},
])
batches = loader(train, shuffle=True)
for epoch in range(1, 4):
    model.eval()
    tail.train()
    model.classifier.train()
    for step, (images, labels) in enumerate(batches, 1):
        opt.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"Epoch {epoch}/3 | batch {step}/{len(batches)}", flush=True)
    print(f"Epoch {epoch} validation:", flush=True)
    score = joint_validation()
    if score < best:
        best, best_epoch = score, epoch
        torch.save({
            "model_state": model.state_dict(), "classes": classes,
            "architecture": saved["architecture"], "preprocessing": saved["preprocessing"],
            "parent_checkpoint": str(base), "training_weights": class_weights.tolist(),
            "epoch": epoch,
        }, new_path)

if best_epoch == 0:
    print("No epoch improved on the original validation score. Keep smoke_weighted.pt.")
else:
    print(f"Selected epoch {best_epoch}. New model: {new_path}", flush=True)
    model.load_state_dict(torch.load(new_path, map_location="cpu", weights_only=True)["model_state"])
    print("D-Fire original: false alarms 1759/2225 | missed smoke 201/2081")
    print("D-Fire new model:", flush=True)
    _, preds = evaluate(external)
    with (run / "dfire_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "reference", "original_prediction", "new_prediction"])
        for row, p in zip(old, preds):
            writer.writerow([row["image"], row["reference"], row["weighted"], classes[p]])
