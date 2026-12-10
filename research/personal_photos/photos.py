"""Index a labelled collection and draw one reproducible test list for every model."""
import csv
import hashlib
import random
import re
from dataclasses import dataclass
from pathlib import Path

LABELS = ("no_smoke", "smoke")
SPLITS = ("train", "test")
FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Photo:
    path: Path
    label: str
    sha256: str
    source: str


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_folders(root):
    for split in SPLITS:
        for label in LABELS:
            (root / split / label).mkdir(parents=True, exist_ok=True)


def source_id(path, class_folder):
    # An optional subfolder identifies one video, burst or event across both labels.
    parts = path.relative_to(class_folder).parts
    if len(parts) > 1:
        return parts[0].casefold()
    match = re.fullmatch(r"(.+?)[_-]frame[_-]?\d+", path.stem, re.IGNORECASE)
    return match[1].casefold() if match else ""


def read_collection(root):
    samples = {split: [] for split in SPLITS}
    seen_files = {}
    seen_sources = {}
    duplicates = 0
    for split in SPLITS:
        for label in LABELS:
            folder = root / split / label
            if not folder.is_dir():
                raise ValueError(f"Missing folder: {folder}. Use --init to create the layout.")
            start = len(samples[split])
            for path in sorted(folder.rglob("*"), key=lambda item: item.relative_to(folder).as_posix()):
                if path.suffix.lower() not in FORMATS or not path.is_file():
                    continue
                digest = file_hash(path)
                source = source_id(path, folder)
                if source and seen_sources.setdefault(source, split) != split:
                    raise ValueError(f"Source '{source}' occurs in train and test. Keep its images together.")
                if digest in seen_files:
                    other_split, other = seen_files[digest]
                    if other_split != split or other.label != label:
                        raise ValueError(f"Identical image in conflicting folders: {other.path} and {path}")
                    duplicates += 1
                    continue
                photo = Photo(path, label, digest, source)
                seen_files[digest] = (split, photo)
                samples[split].append(photo)
            if len(samples[split]) == start:
                raise ValueError(f"Add at least one distinct labelled photo to {folder}")
    return samples, duplicates


def draw_test(photos, per_class, seed):
    rng = random.Random(seed)
    selected = list(photos)
    if per_class is not None:
        selected = []
        for label in LABELS:
            pool = [p for p in photos if p.label == label]
            if not 1 <= per_class <= len(pool):
                raise ValueError(f"--test-per-class must be positive and at most {len(pool)} for {label}.")
            selected.extend(rng.sample(pool, per_class))
    rng.shuffle(selected)
    return selected


def write_rows(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_manifest(path, root, train, test):
    # The test rows are written in exactly the order used in predictions.csv.
    rows = (
        (split, p.path.relative_to(root).as_posix(), p.label, p.sha256, p.source)
        for split, photos in (("train", train), ("test", test)) for p in photos
    )
    write_rows(path, ("split", "image", "reference", "sha256", "source"), rows)
