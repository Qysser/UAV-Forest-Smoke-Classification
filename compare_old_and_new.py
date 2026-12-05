import csv
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "experiments" / "20261128_214150_342856"
PREVIOUS = ROOT / "experiments" / "dfire_20261128_235424_784964" / "predictions.csv"
RUN = ROOT / "experiments" / ("compare_weights_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
PILOT = ROOT / "smoke_pilot_model.pt"
EQUAL = OLD / "smoke_equal.pt"

def read_script(name):
    return (ROOT / name).read_text(encoding="utf-8-sig")

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise SystemExit(f"Script differs from the expected version. Could not match: {old}")
    return source.replace(old, new, 1)

def execute(name, code):
    path = RUN / name
    path.write_text(code, encoding="utf-8")
    subprocess.run([sys.executable, "-u", str(path)], cwd=ROOT, check=True)

def load_predictions(path):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] != "ok":
                raise SystemExit(f"Skipped image in {path}: {row['image']}")
            key = row["image"]
            if key in records:
                raise SystemExit(f"Repeated test image in {path}: {key}")
            records[key] = (row["reference"], row["prediction"])
    return records

def summary(records):
    counts = Counter(records.values())
    fa = counts["no_smoke", "smoke"]
    missed = counts["smoke", "no_smoke"]
    clear = fa + counts["no_smoke", "no_smoke"]
    smoke = missed + counts["smoke", "smoke"]
    return fa, clear, missed, smoke

for path in (PILOT, EQUAL, PREVIOUS, OLD / "image_split.csv"):
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")

previous = load_predictions(PREVIOUS)
if len(previous) != 4306 or summary(previous) != (1759, 2225, 201, 2081):
    raise SystemExit("Saved D-Fire results differ from the recorded baseline.")

train_code = read_script("run_smoke_experiment.py")
test_code = read_script("test_dfire.py")
RUN.mkdir(parents=True)

note = (
    "D-Fire baseline, smoke_weighted.pt, 4306 evaluated, 0 skipped.\n"
    "False alarms: 1759/2225 (79.1%). Missed smoke: 201/2081 (9.7%).\n"
    "Karkkila weighted baseline: 15/37 false alarms, 2/1095 missed smoke.\n"
    "New experiment: double only the no-smoke loss weight.\n"
    "D-Fire was observed before choosing the new weight.\n"
)
(RUN / "experiment_note.txt").write_text(note, encoding="utf-8")
print("Note saved:", RUN / "experiment_note.txt", flush=True)

# Reuse the original training procedure, change the class weight,
# and write the new model to this run's own folder.
train_code = replace_once(
    train_code,
    'for version, clear_weight in [("equal", 1.0), ("weighted", ratio)]:',
    'for version, clear_weight in [("double_weight", 2 * ratio)]:'
)
train_code = replace_once(
    train_code,
    'out = Path("experiments") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")',
    f"out = Path({str(RUN / 'training')!r})"
)

print("\n1/2 Training the new model...", flush=True)
execute("train_new.py", train_code)

# Verify that the new model used the original image split.
def read_split(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return sorted((r["image"], r["reference"], r["split"]) for r in csv.DictReader(f))

if read_split(OLD / "image_split.csv") != read_split(RUN / "training" / "image_split.csv"):
    raise SystemExit("The training split changed. The models cannot be compared fairly.")

new_model = RUN / "training" / "smoke_double_weight.pt"
expected_labels = {image: pair[0] for image, pair in previous.items()}
results = {"weighted": summary(previous)}

print("\n2/2 Testing models on D-Fire...", flush=True)
for name, checkpoint in [("pilot", PILOT), ("equal", EQUAL), ("double_weight", new_model)]:
    print(f"\nTesting {name}: {checkpoint.name}", flush=True)
    code = replace_once(
        test_code, "project = Path(__file__).resolve().parent",
        f"project = Path({str(ROOT)!r})"
    )
    code = replace_once(
        code,
        'checkpoint = project / "experiments" / "20261128_214150_342856" / "smoke_weighted.pt"',
        f"checkpoint = Path({str(checkpoint)!r})"
    )
    code = replace_once(
        code,
        'out = project / "experiments" / ("dfire_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))',
        f"out = Path({str(RUN / name)!r})"
    )
    execute(f"test_{name}.py", code)
    current = load_predictions(RUN / name / "predictions.csv")
    if {image: pair[0] for image, pair in current.items()} != expected_labels:
        raise SystemExit(f"Test images or reference labels changed for {name}.")
    results[name] = summary(current)

print("\nFINAL COMPARISON - D-Fire", flush=True)
with (RUN / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "false_alarms", "clear_images", "missed_smoke", "smoke_images"])
    for name in ("pilot", "equal", "weighted", "double_weight"):
        fa, clear, missed, smoke = results[name]
        writer.writerow([name, fa, clear, missed, smoke])
        print(f"{name:14} false alarms {fa}/{clear} ({fa/clear:.1%})"
              f" | missed smoke {missed}/{smoke} ({missed/smoke:.1%})")

old_fa, _, old_miss, _ = results["weighted"]
new_fa, _, new_miss, _ = results["double_weight"]
print(f"\nNew minus current: false alarms {new_fa-old_fa:+d}, missed smoke {new_miss-old_miss:+d}")
print("New model:", new_model)
print("Comparison:", RUN / "comparison.csv")
