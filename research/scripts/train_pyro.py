"""Fine-tune the weighted Boreal model on Pyro-SDIS training images."""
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
run = research / "runs" / ("pyro_finetune_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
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

print("Original model on Pyro validation:", flush=True)
baseline_score, _ = evaluate(val)
best = baseline_score
best_epoch = 0
new_path = run / "smoke_pyro_finetuned.pt"

# Derive training weights from Pyro's training split alone.
counts = torch.bincount(torch.tensor([y for _, y in train]), minlength=2).float()
if counts.min() == 0:
    raise ValueError("A training class is missing")
class_weights = len(train) / (2 * counts)
print("Pyro training weights:", dict(zip(classes, class_weights.tolist())), flush=True)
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
    score, _ = evaluate(val)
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
