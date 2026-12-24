# AdaBind reproduction release

This file records the release contract for the synchronized GitHub, manuscript and Zenodo artifacts.

The `data/zenodo_adabind_data_v1` folder is a raw-input release. It supports loading the labels, official folds and
ESMFold structures and can start a fresh AdaBind feature computation. It does not by itself reproduce the saved final
models or every manuscript comparison.

## Required artifacts

- The GitHub source commit recorded in `release_manifest.json`.
- `data/AdaBind_data_v1.tar.gz`, whose checksum is recorded in the same manifest.
- The final checkpoints, feature store and cache archives. These are too large for GitHub and must be uploaded to
  the Zenodo record using the same release identifier.
- The compiled main manuscript and supplementary PDF. Their local checksums are recorded when the release manifest is
  generated.

Exact final-model reproduction additionally requires the foundation-model weights, the `final_model` checkpoint bundle,
and the feature-store or cache artifacts. Published baseline tables require the released baseline prediction files.

## Verification

```bash
conda env create -f environment.yml
conda activate AdaBind
python -m pip install -e ".[all,dev]"
python scripts/audit_language.py --root .
python scripts/audit_dataset_integrity.py --root data/zenodo_adabind_data_v1
python -m pytest -q tests/
python scripts/check_setup.py --base data/zenodo_adabind_data_v1
python scripts/check_release.py --base data/zenodo_adabind_data_v1
```

The dataset audit intentionally reports the known exact sequence shared by TestSet300 and TestSetNew46. This is a
documented sequence-dependence caveat. It does not place test labels in model training.

Full-data retraining remains unavailable until the checkpoint, feature-store and cache archives are attached to the
Zenodo release. The repository does not claim that those large artifacts are already synchronized.
