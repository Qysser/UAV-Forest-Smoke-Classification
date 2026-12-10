# Project author: Abdul Mohaimen Raad
"""Continue four independent copies of the desktop classifier on personal photos."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import tempfile

import torch
import torchvision
from PIL import Image
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

if __package__:
    from .photos import LABELS, draw_test, file_hash, make_folders, read_collection, write_manifest, write_rows
else:
    from photos import LABELS, draw_test, file_hash, make_folders, read_collection, write_manifest, write_rows

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app/models/smoke_new_photos.pt"
PILOT = ROOT / "research/models/smoke_pilot_model.pt"
APP_SHA256 = "f923ad233ebd528d0b20fca0f110fb68599c979e741db3207f8c4f93e64efc27"
OFFICIAL = MobileNet_V3_Small_Weights.IMAGENET1K_V1
EPOCHS = 5
LEARNING_RATE = 0.0001
# Order here is (no_smoke, smoke). The app's last 18+18 training run used (1, 1).
VARIANTS = {"same_1_1": (1, 1), "smoke_x2": (1, 2), "no_smoke_x2": (2, 1), "smoke_x4": (1, 4)}


def load_project_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    classes = list(saved["classes"])
    if len(classes) != 2 or set(classes) != set(LABELS):
        raise ValueError(f"{path.name} has unexpected classes: {classes}")
    model = mobilenet_v3_small(weights=None)
    model.classifier = nn.Linear(model.classifier[0].in_features, len(classes))
    model.load_state_dict(saved["model_state"])
    prepare = MobileNet_V3_Small_Weights[saved["preprocessing"]].transforms()
    return model.eval(), prepare, classes, saved


@torch.no_grad()
def extract(model, prepare, photos, description):
    """Freeze the visual layers and keep one 576-value vector per photo on the CPU."""
    print(f"{description}: {len(photos)} photos", flush=True)
    first = model.classifier if isinstance(model.classifier, nn.Linear) else model.classifier[0]
    vectors = torch.empty(len(photos), first.in_features)
    for start in range(0, len(photos), 16):
        batch = []
        for photo in photos[start:start + 16]:
            raw = photo.path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != photo.sha256:
                raise ValueError(f"Image changed during the experiment: {photo.path}")
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    batch.append(prepare(image.convert("RGB")))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Cannot read image: {photo.path}") from exc
        vectors[start:start + len(batch)] = model.avgpool(model.features(torch.stack(batch))).flatten(1)
        if (start + len(batch)) % 1024 == 0:
            print(f"  {start + len(batch)}/{len(photos)}", flush=True)
    return vectors


def fit_head(head, vectors, photos, classes, weights):
    """Use the last app run's five full-batch Adam updates on the output layer."""
    by_label = dict(zip(LABELS, weights))
    targets = torch.tensor([classes.index(photo.label) for photo in photos])
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([by_label[c] for c in classes], dtype=torch.float32))
    optimizer = torch.optim.Adam(head.parameters(), lr=LEARNING_RATE)
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_fn(head(vectors), targets)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def predict(head, vectors, classes):
    head.eval()
    return [classes[index] for batch in vectors.split(256) for index in head(batch).argmax(1).tolist()]


def train_variants(run, train, test, predictions, settings):
    model, prepare, classes, saved = load_project_model(APP)
    train_features = extract(model, prepare, train, "App training features")
    test_features = extract(model, prepare, test, "App test features")
    predictions["app_before"] = predict(model.classifier, test_features, classes)
    for name, weights in VARIANTS.items():
        print(f"Training {name} from {APP.name}", flush=True)
        candidate = deepcopy(model)
        fit_head(candidate.classifier, train_features, train, classes, weights)
        predictions[name] = predict(candidate.classifier, test_features, classes)
        torch.save({
            "model_state": candidate.state_dict(), "classes": classes,
            "architecture": saved["architecture"], "preprocessing": saved["preprocessing"],
            "parent_checkpoint": APP.name, "parent_sha256": settings["app_sha256"],
            "class_loss_weights": dict(zip(LABELS, weights)), "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE, "training_counts": settings["training_counts"],
            "manifest_sha256": settings["manifest_sha256"],
        }, run / f"{name}.pt")


def compare_official(train, test, predictions, seed):
    print("Loading the official ImageNet weights (cached after the first download)...", flush=True)
    try:
        original = mobilenet_v3_small(weights=OFFICIAL).eval()
    except OSError as exc:
        print(f"Official reference unavailable: {exc}. The project models will still be scored.", flush=True)
        return None
    test_features = extract(original, OFFICIAL.transforms(), test, "ImageNet test features")
    # Keep the downloaded 1,000-class answer separately from all binary scores.
    raw_labels = predict(original.classifier, test_features, OFFICIAL.meta["categories"])
    train_features = extract(original, OFFICIAL.transforms(), train, "ImageNet training features")
    torch.manual_seed(seed)
    binary_head = nn.Linear(original.classifier[0].in_features, 2)
    fit_head(binary_head, train_features, train, LABELS, (1, 1))
    predictions["imagenet_with_new_head"] = predict(binary_head, test_features, LABELS)
    return raw_labels


def report(run, data, test, predictions, raw_labels):
    filenames = [photo.path.relative_to(data).as_posix() for photo in test]
    names = list(predictions)
    rows = (
        (filenames[i], photo.label, *(predictions[name][i] for name in names),
         raw_labels[i] if raw_labels is not None else "")
        for i, photo in enumerate(test)
    )
    write_rows(run / "predictions.csv", ("image", "reference", *names, "imagenet_raw_top1"), rows)

    counts = Counter(photo.label for photo in test)
    clear, smoke = counts["no_smoke"], counts["smoke"]
    table = []
    with (run / "mistakes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "image", "reference", "prediction", "error"))
        for name, answers in predictions.items():
            fa = missed = 0
            for path, photo, answer in zip(filenames, test, answers, strict=True):
                if photo.label == answer:
                    continue
                false_alarm = photo.label == "no_smoke"
                fa += int(false_alarm)
                missed += int(not false_alarm)
                writer.writerow((name, path, photo.label, answer, "false_alarm" if false_alarm else "missed_smoke"))
            correct = len(test) - fa - missed
            # All rows share denominators. An integer numerator preserves exact ties.
            score = (clear - fa) * smoke + (smoke - missed) * clear
            table.append((score, name, fa, missed, correct))

    ordered = sorted(table, key=lambda row: (-row[0], row[1]))
    summary = []
    previous_score = None
    for position, (score, name, fa, missed, correct) in enumerate(ordered, start=1):
        if score != previous_score:
            rank = position
        previous_score = score
        accuracy = 100 * correct / len(test)
        balanced = 100 * score / (2 * clear * smoke)
        summary.append((rank, name, fa, clear, missed, smoke, correct, len(test), f"{accuracy:.2f}", f"{balanced:.2f}"))
        print(f"{rank:>2}. {name:<22} correct {correct}/{len(test)} | false alarms {fa}/{clear}"
              f" | missed smoke {missed}/{smoke} | balanced accuracy {balanced:.2f}%")
    write_rows(run / "comparison.csv",
               ("rank", "model", "false_alarms", "smoke_free_images", "missed_smoke", "smoke_images",
                "correct", "total", "accuracy_percent", "balanced_accuracy_percent"), summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/personal")
    parser.add_argument("--init", action="store_true", help="Create the four input folders and exit")
    parser.add_argument("--test-per-class", type=int, help="Randomly draw this many held-out images per class")
    parser.add_argument("--seed", type=int, default=42, help="Shared draw and fresh ImageNet head seed")
    args = parser.parse_args()
    data = args.data.resolve()
    if args.init:
        make_folders(data)
        print(f"Ready for your photos: {data}")
        return

    samples, duplicates = read_collection(data)
    train = samples["train"]
    test = draw_test(samples["test"], args.test_per_class, args.seed)
    app_hash = file_hash(APP)
    if app_hash != APP_SHA256:
        raise ValueError(f"This experiment uses the verified app checkpoint {APP.name} ({APP_SHA256})."
                         f" The file present has SHA-256 {app_hash}.")
    runs = ROOT / "research/runs"
    runs.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().strftime(".personal_%Y%m%d_%H%M%S_")
    with tempfile.TemporaryDirectory(dir=runs, prefix=prefix) as temporary:
        run = Path(temporary)
        write_manifest(run / "manifest.csv", data, train, test)
        settings = {
            "seed": args.seed, "test_per_class": args.test_per_class,
            "training_counts": dict(Counter(p.label for p in train)),
            "available_test_counts": dict(Counter(p.label for p in samples["test"])),
            "evaluated_test_counts": dict(Counter(p.label for p in test)), "duplicates_skipped": duplicates,
            "manifest_sha256": file_hash(run / "manifest.csv"), "app_sha256": app_hash, "pilot_sha256": file_hash(PILOT),
            "official_weights": OFFICIAL.name, "class_loss_weights": {n: dict(zip(LABELS, w)) for n, w in VARIANTS.items()},
            "epochs": EPOCHS, "learning_rate": LEARNING_RATE, "optimizer": "Adam", "trainable_layer": "classifier",
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        }
        print(f"Train: {settings['training_counts']} | Test: {settings['evaluated_test_counts']}"
              f" | Exact duplicates skipped: {duplicates}", flush=True)
        predictions = {}
        train_variants(run, train, test, predictions, settings)
        pilot, prepare, classes, _ = load_project_model(PILOT)
        predictions["pilot_20"] = predict(pilot.classifier, extract(pilot, prepare, test, "Pilot test features"), classes)
        raw_labels = compare_official(train, test, predictions, args.seed)
        settings["official_reference_available"] = raw_labels is not None
        report(run, data, test, predictions, raw_labels)
        (run / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        # A completed run appears at its final path only when all its outputs are written.
        completed = runs / run.name.lstrip(".")
        run.rename(completed)
    print(f"Saved: {completed}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
