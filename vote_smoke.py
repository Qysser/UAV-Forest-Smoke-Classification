"""Vote on a new photograph or replay saved predictions. Author: Abdul Mohaimen Raad."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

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


    decided = len(seen) - reviews
    if decided:
        print(f"Accuracy on automatic decisions: {correct}/{decided} ({correct/decided:.2%})")
    print(f"False alarms: {counts['no_smoke', 'smoke']} | Missed smoke: {counts['smoke', 'no_smoke']}")


def evaluate_folder(folder, models):
    from app.smoke_app import load_model, predict_image

    if (folder / "test").is_dir():
        folder = folder / "test"
    photos = []
    for label in LABELS:
        group = folder / label
        if not group.is_dir():
            raise SystemExit(f"Missing labelled folder: {group}")
        photos.extend((path, label) for path in sorted(group.rglob("*"))
                      if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not photos:
        raise SystemExit(f"No test photos found in {folder}")
    for name in MODELS:
        load_model(models / f"{name}.pt")
    with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", prefix="vote_results_",
                            suffix=".csv", dir=Path.cwd(), delete=False) as report:
        writer = csv.DictWriter(report, fieldnames=["image", "reference", *MODELS, "decision", "error"])
        writer.writeheader()
        for index, (photo, label) in enumerate(photos, 1):
            votes = {}
            error = ""
            try:
                for name in MODELS:
                    votes[name] = predict_image(photo, models / f"{name}.pt")
            except Exception as exc:
                error = str(exc)
            writer.writerow(dict(image=photo.relative_to(folder).as_posix(), reference=label,
                                 **votes, decision=decision(votes), error=error))
            if index % 20 == 0 or index == len(photos):
                print(f"Processed {index}/{len(photos)}", flush=True)
    replay(Path(report.name))
    print("Per-image results:", report.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--predictions", type=Path, help="Replay a saved predictions.csv")
    group.add_argument("--models", type=Path, help="Folder containing the four .pt files")
    parser.add_argument("--image", type=Path, help="Image to classify")
    parser.add_argument("--test-folder", type=Path, help="Evaluate all photos in smoke/ and no_smoke/")
    args = parser.parse_args()
    if args.test_folder:
        if not args.models or args.image or args.predictions:
            parser.error("--test-folder requires --models and runs independently of single-image and replay modes")
        evaluate_folder(args.test_folder, args.models)
        return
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
