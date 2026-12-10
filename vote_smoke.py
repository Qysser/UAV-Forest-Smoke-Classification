"""Vote on a new photograph or replay saved predictions. Author: Abdul Mohaimen Raad."""
import argparse
import csv
from collections import Counter
from pathlib import Path

MODELS = ("same_1_1", "smoke_x2", "no_smoke_x2", "smoke_x4")
LABELS = ("smoke", "no_smoke")


def decision(votes):
    if any(votes.get(name) not in LABELS for name in MODELS):
        return "review"
    smoke = sum(votes[name] == "smoke" for name in MODELS)
    if smoke == 2:
        return "review"
    return "smoke" if smoke > 2 else "no_smoke"


def replay(path):
    counts = Counter()
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "reference", *MODELS}.issubset(reader.fieldnames or ()):
            raise ValueError("Choose predictions.csv from the four-variant experiment.")
        for row in reader:
            name, actual = row["image"], row["reference"]
            if not name or name in seen or actual not in LABELS:
                raise ValueError(f"Invalid or duplicate labelled row: {name}")
            seen.add(name)
            counts[actual, decision(row)] += 1
    print("Reference | Smoke | No smoke | Human review")
    for label in LABELS:
        print(label, *(counts[label, outcome] for outcome in (*LABELS, "review")), sep=" | ")
    correct = sum(counts[label, label] for label in LABELS)
    reviews = sum(counts[label, "review"] for label in LABELS)
    print(f"Photos: {len(seen)} | Correct automatic decisions: {correct} | Human review: {reviews}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--predictions", type=Path, help="Replay a saved predictions.csv")
    group.add_argument("--models", type=Path, help="Folder containing the four .pt files")
    parser.add_argument("--image", type=Path, help="Image to classify")
    args = parser.parse_args()
    if args.predictions:
        if args.image:
            parser.error("--image is for live prediction")
        replay(args.predictions)
        return
    folder, photo = args.models, args.image
    if folder is None or photo is None:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        try:
            if folder is None:
                selected = filedialog.askdirectory(title="Choose the run folder containing the four models")
                if not selected:
                    return
                folder = Path(selected)
            if photo is None:
                selected = filedialog.askopenfilename(title="Choose a forest photo")
                if not selected:
                    return
                photo = Path(selected)
        finally:
            root.destroy()
    from app.smoke_app import predict_image
    votes = {}
    for name in MODELS:
        try:
            votes[name] = predict_image(photo, folder / f"{name}.pt")
        except Exception as error:
            print(f"{name}: unavailable ({error})")
        else:
            print(f"{name}: {votes[name]}")
    print("Decision:", decision(votes))


if __name__ == "__main__":
    main()
