# Repeat an experiment

The [results and CSV evidence](../README.md) are ready to read. To rerun training, use the app's Python environment, install `pyarrow` and `PyYAML`, and unpack the datasets **beside** the repository folder:

- `smoke_dataset/` — Boreal JPGs and matching TXT labels, with their original file names.
- `dfire_test/archive/data/` — D-Fire train/test splits and labels. Keep the dataset YAML under `dfire_test/archive/`.
- `dfire_test/Pyro-SDIS/` — Pyro-SDIS train and validation Parquet files.

From the repository root, prefix a script path with `python`. Each experiment writes to a new directory under `research/runs/`.

| Script | What it does |
|---|---|
| [train_class_weights.py](train_class_weights.py) | Trains equal and weighted classifiers on Boreal and tests on Karkkila. Add `--double-weight` for the follow-up. |
| [evaluate_dfire.py](evaluate_dfire.py) | Tests the saved weighted model on D-Fire. Use `--checkpoint` to select another model. |
| [compare_weights.py](compare_weights.py) | Trains the double-weight model and compares pilot, equal, weighted and double-weight predictions on D-Fire. |
| [train_pyro.py](train_pyro.py) | Starts from the saved weighted model and trains on Pyro-SDIS. |
| [train_joint.py](train_joint.py) | Starts from the same weighted model and trains on Pyro-SDIS and D-Fire together. |

The pilot, equal and weighted checkpoints used by these scripts are in [models](../models/). To run the desktop demo, follow the [app instructions](../../app/README.md).
