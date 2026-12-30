# AdaBind

AdaBind predicts protein residues that bind metal ions, small molecules, DNA or RNA. It combines ESM-2 and ESM-IF1 embeddings with atom-level coordination descriptors for metal ions and candidate-region hypergraphs for small molecules and nucleic acids. Explore predictions in [BindSite Explorer](https://projectproteinbinding-bindsite-explorer.static.hf.space/#/).

![AdaBind overview](assets/figures/figure1_overview.png)

## Benchmark

The AdaBind benchmark uses the splits distributed with bindEmbed21DL and bindNode24. DNA and RNA targets combine protein-level BioLiP2 class annotations with the original residue-level nucleic-acid contact masks. The benchmark structures used for prediction are ESMFold models. The structure-supported case studies use experimental PDB complexes.

**Area under the precision–recall curve (AUPRC), pooled over residues**

| Ligand | TestSet300 | TestSetNew46 |
| --- | ---: | ---: |
| Metal ions | 0.386 | 0.682 |
| Small molecules | 0.486 | 0.470 |
| DNA | 0.467 | 0.207 |
| RNA | 0.307 | 0.036 |

The TestSetNew46 estimates for DNA and RNA are imprecise because only 4 and 6 proteins carry the respective labels.

## Installation

Install with Anaconda or Miniconda and run the commands below from the repository root.

```bash
git clone https://github.com/MarkusKhoa/AdaBind_Project.git
cd AdaBind_Project
conda env create -f environment.yml
conda activate AdaBind
python -m pip install -e .
mkdir -p downloads
```

## Benchmark evaluation

Save `adabind_benchmark_predictions.zip` from the [AdaBind benchmark deposit on Zenodo](https://doi.org/10.5281/zenodo.25701811) in `downloads/`. The [artifact manifest](release_artifacts.json) gives archive names and SHA-256 digests. `prepare_release.py` verifies each digest before extraction.

```bash
python scripts/prepare_release.py --tier benchmark --source downloads --destination data/release
python scripts/evaluate_benchmark.py --base data/release/benchmark --out results/benchmark
```

The evaluator checks the sequences, residue labels and official folds and regenerates the benchmark tables, paired confidence intervals and figures. AdaBind thresholds maximise pooled Matthews correlation on development predictions. The evaluator reports thresholded metrics as per-protein means using proteins with at least one labelled or predicted positive residue. It uses 10,000 protein bootstrap draws (seed 2026) and reports sensitivity to the exact sequence shared by the test sets. For a quick check of the point estimates, add `--boot 20 --no-figures`.

The [curated contact mappings](assets/cases/verified_contacts.csv) support the structure-based case analysis.

```bash
python scripts/evaluate_cases.py --base data/release/benchmark \
  --contacts assets/cases/verified_contacts.csv --out results/benchmark/cases
```

## Inference

Save `adabind_checkpoints.zip` in `downloads/`. This CPU example predicts metal-binding residues from a supplied structure and embeddings using the trained fold checkpoints.

```bash
python scripts/prepare_release.py --tier inference --source downloads --destination data/release
python scripts/run_inference.py --base data/release/checkpoints
```

## Training

Save `adabind_benchmark_data.tar.gz`, `adabind_exact_structures.tar.gz` and `adabind_training_inputs.tar.gz` in `downloads/`. Together they provide the labels, official folds, sequence-matched structures, precomputed features and candidate memberships for the four tasks and the merged nucleic-acid control.

```bash
python scripts/prepare_release.py --tier training --source downloads --destination data/release
python scripts/check_release.py --strict --tier training --base data/release
python scripts/training_workflow.py --base data/release --work data/release/training_bundle \
  train --run results/training
```

Validation checks input hashes, protein and residue order, feature schemas and candidate memberships. Four development entries without matching structures are excluded. For a one-fold smoke test, add `--task metal --fold 1 --seed 42 --epochs 1 --device cpu`. After a full fit, use the benchmark predictions archive to evaluate the new predictions.

```bash
python scripts/training_workflow.py --base data/release --work data/release/training_bundle \
  evaluate --run results/training --benchmark data/release/benchmark
```

### Evaluate trained models

Save `adabind_trained_models.tar.gz` in `downloads/` after preparing the benchmark and training inputs. The archive contains 45 fold checkpoints for the four ligand classes and the merged nucleic-acid control. Use these checkpoints and the precomputed features to generate residue-level predictions and compare them with the published benchmark results.

```bash
python scripts/prepare_release.py --tier trained-models --source downloads --destination data/release
python scripts/training_workflow.py --base data/release --work data/release/training_bundle \
  train --checkpoint-source data/release/trained_models --run results/replay --device cpu
python scripts/training_workflow.py --base data/release --work data/release/training_bundle \
  evaluate --run results/replay --benchmark data/release/benchmark
```

### Feature generation

To regenerate the features and candidates, make the [ESM-IF1 dependencies](scripts/esmif_embed.py) available to the feature-generation interpreter. Set `PBIND_ESM_MODEL` and `PBIND_ESMIF_WEIGHTS` to the local ESM-2 directory and ESM-IF1 checkpoint. The [artifact manifest](release_artifacts.json) provides upstream links and SHA-256 digests. The sequence-matched structures are supplied with the training inputs.

```bash
python scripts/training_workflow.py --base data/release --work results/features \
  prepare --structures data/release/exact_structures
```

## Repository layout and tests

- `src/pbind/`: installable Python package (`pbind`) containing residue features, candidate pocket/patch builders, neural architectures, inference (`pbind.Predictor`), and exploratory development ablations (`pbind.pipelines.metal_ablation`, `pbind.pipelines.message_ablation`).
- `scripts/`: command-line entry points for preparing archives, evaluating benchmarks and case studies, running inference, and reproducing training.
- `tests/`: unit and integration tests covering features, models, release validation, and workflow integrity:

```bash
python -m pytest -v
```

## Citation and licenses

Cite [AdaBind software on Zenodo](https://doi.org/10.5281/zenodo.25702182) using [CITATION.cff](CITATION.cff). Cite the [AdaBind benchmark deposit](https://doi.org/10.5281/zenodo.25701811) separately. Identical benchmark archives are available from the [GitHub Release](https://github.com/MarkusKhoa/AdaBind_Project/releases/tag/0.1.0).

The source code is distributed under the [MIT License](LICENSE). AdaBind-owned data, scores and checkpoints are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party data and foundation models retain their original license terms.
