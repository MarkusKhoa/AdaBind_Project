# Reproducibility

AdaBind separates the public source package from large release artifacts. The GitHub repository contains the model code,
release checks, synthetic tests and the manuscript overview figure. Data, checkpoints, feature stores, caches, baseline
predictions and foundation-model files are distributed through the organized [Drive release folder](https://drive.google.com/drive/folders/1p1otDOkwUxQbG6PBc3XxNF9dOyHcbRHW).

## Release checks

Run these commands inside the `AdaBind` Conda environment:

```bash
python scripts/audit_language.py --root .
python scripts/audit_dataset_integrity.py --root data/zenodo_adabind_data_v1
python scripts/check_setup.py --base data/zenodo_adabind_data_v1
python scripts/check_release.py --base data/zenodo_adabind_data_v1
python -m pytest -q tests/
```

`check_release.py` reports three tiers. Raw recomputation uses labels, official folds and ESMFold structures. Final
inference additionally needs frozen checkpoints and the feature store. Manuscript-level tables additionally need the
baseline prediction artifacts.

## Locked evaluation

All model and threshold choices are made on DevSet1010 out-of-fold predictions. TestSet300 and TestSetNew46 are scored
only after these choices are fixed. Reported AUPRC is pooled over residues. Macro per-protein localisation results use
the same frozen prediction files and are reported separately.

## Inputs

- `data/zenodo_adabind_data_v1` contains labels, official folds and benchmark structures.
- `final_model/` contains frozen task checkpoints and the profile manifest.
- `feature_store/` contains precomputed blocks or can be rebuilt from raw inputs.
- `model_weights/` contains optional ESM-2, ESM-IF1, ProtT5 and ESMFold weights for new-protein inference.
- `baseline_reproduction_master_v6/` contains frozen comparator predictions used for benchmark tables.

The release manifest records the available artifact checksums. Foundation-model downloads must use the model identifiers
and tokenizer settings recorded by the release that produced the checkpoints.

## Artifact preparation

The Drive release has canonical extracted folders and archive copies. Use `scripts/prepare_release.py` for the archive
tiers and run it with `--check-only` after linking the larger feature-store, cache and foundation-model folders from the
Drive source workspace. The archive-to-Drive mapping is maintained in [`release_artifacts.json`](release_artifacts.json).

```bash
python scripts/prepare_release.py --tier raw --source /path/to/downloads --destination /path/to/release
python scripts/prepare_release.py --tier inference --source /path/to/downloads --destination /path/to/release
python scripts/prepare_release.py --tier training --source /path/to/downloads --destination /path/to/release --check-only
```

The training tier requires the labels, official folds, benchmark structures, feature store, task-specific caches,
candidate banks, foundation-model files and frozen baseline predictions. The helper verifies the archive members and
SHA-256 values before extraction.
