# Reproducibility

Use the environment and download directory in the [README](README.md). The [artifact manifest](release_artifacts.json) lists archive names and SHA-256 checksums. The [benchmark profile](benchmark_profile.json) records the predictor configuration, decision thresholds and reference metrics.

## Evaluation protocol

The evaluator checks residue alignment, labels, fold assignments and decision thresholds. It pools residues for AUPRC and AUROC. It selects one threshold per AdaBind task by maximising pooled Matthews correlation on out-of-fold DevSet1010 predictions over 100 thresholds from 0.10 to 0.99. Thresholded metrics are averaged over proteins with at least one labelled or predicted positive residue. The full run uses 10,000 protein bootstrap draws with seed 2026. It reports sensitivity to the exact sequence shared by TestSet300 and TestSetNew46.

For a quick check of the point estimates, add `--boot 20 --no-figures` to the benchmark command. The structure-supported cases use the same benchmark archive and [curated contact mappings](assets/cases/verified_contacts.csv).

```bash
python scripts/reproduce_cases.py --base data/release/benchmark \
  --contacts assets/cases/verified_contacts.csv --out results/benchmark/cases
```

## Training

Save these three archives in `downloads/`.

- `adabind_benchmark_data.tar.gz` from Zenodo supplies labels and official folds.
- Exact-sequence chain structures. [`adabind_exact_structures.tar.gz`](https://drive.google.com/file/d/17tjCMXt-NCGZFf8LhQwAkEV_4F2QBszE/view)
- Precomputed features and candidate memberships (1.23 GiB). [`adabind_training_inputs.tar.gz`](https://drive.google.com/file/d/18nbG50IZ9jvzqFt2MsO2YD0sQ_FcCb-P/view)

```bash
python scripts/prepare_release.py --tier training --source downloads --destination data/release
python scripts/check_release.py --strict --tier training --base data/release
python scripts/reproduce_training.py --base data/release --work data/release/training_bundle \
  train --run results/training
```

The training archive supplies the feature bank and candidate memberships for all four tasks and the merged nucleic-acid control. The validation step checks input hashes, protein and residue order, feature schemas and candidate memberships. Four development entries lack matching structures and are excluded by the benchmark profile. For a single-fold fit, add `--task metal --fold 1 --seed 42`. The training command writes checkpoints and predictions under `--run`.

Extract the benchmark predictions as shown in the README to evaluate a complete training run.

```bash
python scripts/reproduce_training.py --base data/release --work data/release/training_bundle \
  evaluate --run results/training --benchmark data/release/benchmark
```

## Checkpoint replay

Save the trained fold checkpoint archive (113 MiB) in `downloads/`. It contains 45 checkpoints across the four ligand classes and the merged nucleic-acid control. Extract the training inputs and benchmark predictions before running checkpoint replay. [`adabind_trained_models.tar.gz`](https://drive.google.com/file/d/1FtYlbADYfAAX9__LFCuzhr_DodowFc5F/view)

```bash
python scripts/prepare_release.py --tier trained-models --source downloads --destination data/release
python scripts/reproduce_training.py --base data/release --work data/release/training_bundle \
  train --checkpoint-source data/release/trained_models --run results/replay --device cpu
python scripts/reproduce_training.py --base data/release --work data/release/training_bundle \
  evaluate --run results/replay --benchmark data/release/benchmark
```

Replay loads the supplied weights and recomputes development and test predictions. The archive includes a comparison with the deposited scores.

## Feature generation

The training archive supplies precomputed features. To regenerate them, make the dependencies in the [ESM-IF1 setup](scripts/esmif_embed.py) available to the feature-generation interpreter and set `PBIND_ESM_MODEL` and `PBIND_ESMIF_WEIGHTS` to the local ESM-2 model directory and ESM-IF1 checkpoint. The [artifact manifest](release_artifacts.json) links to the foundation weights. With the released structures, run:

```bash
python scripts/reproduce_training.py --base data/release --work results/features \
  prepare --structures data/release/exact_structures
```
