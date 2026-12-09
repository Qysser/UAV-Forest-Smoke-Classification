"""Train the double-weight model and compare four classifiers on the same D-Fire photos."""
import csv
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
RESEARCH = SCRIPTS.parent
EVIDENCE = RESEARCH / "evidence"
MODELS = RESEARCH / "models"


def load_predictions(path, prediction_column):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            image = row["image"]
            if row.get("status", "ok") != "ok":
                raise ValueError(f"Skipped image in {path}: {image}")
            if image in records:
                raise ValueError(f"Repeated image in {path}: {image}")
            records[image] = row["reference"], row[prediction_column]
    return records


def summary(records):
    counts = Counter(records.values())
    false_alarms = counts["no_smoke", "smoke"]
    missed = counts["smoke", "no_smoke"]
    clear_total = false_alarms + counts["no_smoke", "no_smoke"]
    smoke_total = missed + counts["smoke", "smoke"]
    return false_alarms, clear_total, missed, smoke_total


def read_split(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return sorted((r["image"], r["reference"], r["split"]) for r in csv.DictReader(file))


def main():
    previous = load_predictions(EVIDENCE / "dfire" / "predictions.csv", "weighted")
    if len(previous) != 4306 or summary(previous) != (1759, 2225, 201, 2081):
        raise SystemExit("The saved D-Fire baseline differs from the original run.")

    run = RESEARCH / "runs" / datetime.now().strftime("compare_weights_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    (run / "experiment_note.txt").write_text(
        "The smoke-free weight was doubled after inspecting D-Fire baseline results.\n",
        encoding="utf-8",
    )
    training = run / "training"
    subprocess.run(
        [sys.executable, "-u", str(SCRIPTS / "train_class_weights.py"),
         "--double-weight", "--output", str(training)], check=True,
    )
    if read_split(EVIDENCE / "boreal" / "image_split.csv") != read_split(training / "image_split.csv"):
        raise SystemExit("The Boreal training or test images changed.")

    models = {
        "pilot": MODELS / "smoke_pilot_model.pt",
        "equal": MODELS / "smoke_equal.pt",
        "double_weight": training / "smoke_double_weight.pt",
    }
    expected_labels = {image: pair[0] for image, pair in previous.items()}
    results = {"weighted": summary(previous)}
    for name, checkpoint in models.items():
        out = run / name
        subprocess.run(
            [sys.executable, "-u", str(SCRIPTS / "evaluate_dfire.py"),
             "--checkpoint", str(checkpoint), "--output", str(out)], check=True,
        )
        records = load_predictions(out / "predictions.csv", "prediction")
        if {image: pair[0] for image, pair in records.items()} != expected_labels:
            raise SystemExit(f"D-Fire images or reference labels changed for {name}.")
        results[name] = summary(records)

    with (run / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "false_alarms", "clear_images", "missed_smoke", "smoke_images"])
        for name in ("pilot", "equal", "weighted", "double_weight"):
            fa, clear, missed, smoke = results[name]
            writer.writerow([name, fa, clear, missed, smoke])
            print(f"{name}: false alarms {fa}/{clear} ({fa/clear:.1%}), missed smoke {missed}/{smoke} ({missed/smoke:.1%})")

    old_fa, _, old_missed, _ = results["weighted"]
    new_fa, _, new_missed, _ = results["double_weight"]
    print(f"Double minus weighted: false alarms {new_fa-old_fa:+d}, missed smoke {new_missed-old_missed:+d}")
    print("New model:", models["double_weight"])
    print("Comparison:", run / "comparison.csv")


if __name__ == "__main__":
    main()
