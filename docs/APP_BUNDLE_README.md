# AdaBind application bundle

`scripts/make_app_bundle.py` creates a self-contained application bundle from a data root containing `final_model/`,
`model_weights/` and `golden_set/`.

```bash
python scripts/make_app_bundle.py
python verify_installation.py --final-model-dir . --weights-dir model_weights --golden-dir golden_set
```

The bundle includes the `pbind` source package, the application requirements, the ESM-IF embedding helper, the final
model manifest and the golden-set verification inputs. It does not include training data, training caches or notebooks.

The application contract and input validation rules are documented in `APP_INTEGRATION.md`.
