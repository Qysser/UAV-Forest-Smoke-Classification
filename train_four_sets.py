"""Train independent A-D heads and score two labelled collections. Abdul Mohaimen Raad."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile

from research.personal_photos.photos import FORMATS, LABELS, Photo, file_hash, source_id, write_rows
from research.personal_photos.run import APP, APP_SHA256, ROOT, extract, fit_head, load_project_model, predict
from vote_smoke import MODELS, decision
import torch

NAMES = tuple("model_" + letter for letter in "ABCD")


def images(folder):
    if not folder.is_dir():
        raise ValueError(f"Missing folder: {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS)


def labelled(folder):
    for label in LABELS:
        group = folder / label
        for path in images(group):
            yield path, label, source_id(path, group)


def read_box_classes(label, mapping):
    ids = set()
    for line_no, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"line {line_no}: expected 5 fields, found {len(fields)}")
        try:
            class_id = int(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"line {line_no}: invalid number in {line!r}") from exc
        if class_id not in mapping:
            raise ValueError(f"line {line_no}: class {class_id} absent from YAML")
        if not all(0 <= value <= 1 for value in coordinates):
            raise ValueError(f"line {line_no}: coordinates outside [0,1]: {fields[1:]}")
        ids.add(class_id)
    return ids


def annotations(folder, names_file, skipped):
    import yaml
    names = yaml.safe_load(names_file.read_text(encoding="utf-8-sig"))["names"]
    mapping = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    smoke = {k for k, v in mapping.items() if str(v).strip().lower() == "smoke"}
    if not smoke:
        raise ValueError(f"No smoke class in {names_file}")
    print("Annotation classes:", mapping)
    by_name = {}
    for txt in folder.rglob("*"):
        if txt.is_file() and txt.suffix.lower() == ".txt" and any(
                p.lower() == "labels" for p in txt.relative_to(folder).parts[:-1]):
            by_name.setdefault(txt.stem.casefold(), []).append(txt)
    paths = images(folder)
    frequency = Counter(p.stem.casefold() for p in paths)
    for path in paths:
        imgs = next((p for p in path.parents if p.is_relative_to(folder)
                     and p.name.lower() == "images"), folder)
        rel = path.relative_to(imgs).with_suffix(".txt")
        candidates = {folder / "labels" / rel, path.with_suffix(".txt")}
        if imgs != folder:
            candidates.add(imgs.parent / "labels" / rel)
        matches = [p for p in candidates if p.is_file()]
        key = path.stem.casefold()
        if not matches and frequency[key] == 1:
            matches = by_name.get(key, [])
        if len(matches) != 1:
            reason = "missing or ambiguous annotation"
            skipped.append((path.relative_to(folder).as_posix(), reason))
            continue
        label = matches[0]
        try:
            ids = read_box_classes(label, mapping)
        except (ValueError, OSError) as exc:
            skipped.append((path.relative_to(folder).as_posix(), f"{label.relative_to(folder)}: {exc}"))
            continue
        yield path, "smoke" if ids & smoke else "no_smoke", source_id(path, imgs)


def evaluate(out, photos, heads, base, prepare, classes, data):
    out.mkdir()
    vectors = extract(base, prepare, photos, out.name)
    answers = {k: predict(head, vectors, classes) for k, head in heads.items()}
    rows, review = [], []
    totals = {k: Counter() for k in (*heads, "vote")}
    for i, photo in enumerate(photos):
        votes = [answers[k][i] for k in heads]
        verdict = decision(dict(zip(MODELS, votes[1:], strict=True)))
        row = (photo.path.relative_to(data).as_posix(), photo.label, *votes, verdict)
        rows.append(row)
        if verdict != photo.label or any(x != photo.label for x in votes):
            review.append(row)
        for k, answer in zip(totals, (*votes, verdict), strict=True):
            totals[k][photo.label, answer] += 1
    header = ("image", "reference", *heads, "vote")
    write_rows(out / "predictions.csv", header, rows)
    write_rows(out / "inspect.csv", header, review)
    summary = []
    for k, c in totals.items():
        correct = sum(c[label, label] for label in LABELS)
        deferred = sum(c[label, "review"] for label in LABELS)
        decided = len(rows) - deferred
        accuracy = round(100 * correct / decided, 2) if decided else ""
        summary.append((k, len(rows), correct, c["no_smoke","smoke"], c["smoke","no_smoke"], deferred, accuracy))
    write_rows(out / "summary.csv", ("model","photos","correct","false_alarms","missed_smoke","review","decided_accuracy_pct"), summary)
    print(out.name, "vote (total, correct, false alarms, misses, review, decided accuracy %):", summary[-1][1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, help="Original YOLO dataset YAML with names")
    args = parser.parse_args()
    data = args.data.resolve()
    first = data / "test_shared"
    if not args.yaml:
        found = sorted(set(first.glob("*.yaml")) | set(data.glob("*.yaml")) | set(first.glob("*.yml")) | set(data.glob("*.yml")))
        if len(found) != 1:
            raise SystemExit("Supply --yaml with the original annotation dataset YAML (names field).")
        args.yaml = found[0]
    groups, seen, sources = {}, {}, {}
    shared_training_sources = set()
    training_copies = {}
    skipped_copies = []
    splits = [f"train_{x}" for x in "ABCD"] + ["test_shared","test_shared_2"]
    skipped_annotations = []
    for split in splits:
        records = annotations(first, args.yaml, skipped_annotations) if split == "test_shared" else labelled(data / split)
        photos = []
        local = {}
        for path, label, source in records:
            sha = file_hash(path)
            if sha in local:
                if local[sha] != label:
                    raise ValueError(f"Conflicting reference labels: {path}")
                continue
            local[sha] = label
            for key, index in ((source, sources), (sha, seen)):
                if not key:
                    continue
                prev = index.setdefault(key, (split, path))
                if prev[0] != split and (prev[0].startswith("train") or split.startswith("train")):
                    if not (prev[0].startswith("train") and split.startswith("train")):
                        raise ValueError(f"Training/test overlap: {prev[1]} and {path}")
                    if index is sources:
                        shared_training_sources.add((source, prev[0], split))
            if split.startswith("train"):
                if sha in training_copies:
                    first_path, first_label = training_copies[sha]
                    if label != first_label:
                        raise ValueError(f"Conflicting training labels: {first_path} and {path}")
                    skipped_copies.append((sha, label, first_path.relative_to(data), path.relative_to(data)))
                    continue
                training_copies[sha] = (path, label)
            photos.append(Photo(path, label, sha, source))
        if split == "test_shared" and skipped_annotations:
            print(f"Excluded {len(skipped_annotations)} unscored images; first: {skipped_annotations[0]}", flush=True)
        counts = Counter(p.label for p in photos)
        if not photos or (split.startswith("train") and set(counts) != set(LABELS)):
            raise ValueError(f"Check image counts in {split}: {counts}")
        groups[split] = photos
        print(split, dict(counts), flush=True)
    if file_hash(APP) != APP_SHA256:
        raise ValueError("Unexpected starting checkpoint")
    base, prepare, classes, saved = load_project_model(APP)
    runs = ROOT / "research/runs"
    runs.mkdir(exist_ok=True, parents=True)
    run = Path(tempfile.mkdtemp(prefix="separate_", dir=runs))
    print("Run folder:", run, flush=True)
    write_rows(run / "unscored_annotations.csv", ("image","reason"), skipped_annotations)
    write_rows(run / "skipped_training_copies.csv", ("sha256","label","kept","skipped"), skipped_copies)
    print("Exact copies skipped across training folders:", len(skipped_copies), flush=True)
    write_rows(run / "shared_training_sources.csv", ("source", "first_group", "other_group"), sorted(shared_training_sources))
    print("Shared training source/group pairs:", len(shared_training_sources), flush=True)
    heads = {"app_before": base.classifier}
    for letter, name in zip("ABCD", NAMES):
        photos = groups["train_" + letter]
        head = deepcopy(base.classifier)
        fit_head(head, extract(base, prepare, photos, name), photos, classes, (1, 1))
        candidate = deepcopy(base)
        candidate.classifier = head
        torch.save({"classes": classes, "architecture": saved["architecture"], "preprocessing": saved["preprocessing"],
                    "model_state": candidate.state_dict(), "parent_sha256": APP_SHA256}, run / (name + ".pt"))
        heads[name] = head
    for split in ("test_shared","test_shared_2"):
        evaluate(run / split, groups[split], heads, base, prepare, classes, data)
    print("Completed:", run)


if __name__ == "__main__":
    main()
