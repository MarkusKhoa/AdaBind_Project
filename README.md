# AdaBind

AdaBind predicts protein residues that bind metal ions, small molecules, DNA and RNA.

![AdaBind overview](assets/figures/figure1_overview.png)

- **Metal coordination** combines atom-level donor chemistry and geometry with ESM-2 and ESM-IF1 in a residue classifier.
- **Candidate-context hypergraphs** represent label-free pockets and surface patches as groups of residues. Gated message passing gives each residue the context of the candidate regions it belongs to.

## Reproduce the manuscript

### Set up the environment

```bash
git clone https://github.com/MarkusKhoa/AdaBind_Project.git
cd AdaBind_Project
conda env create -f environment.yml
conda activate AdaBind
mkdir -p downloads
```

### Download the release archives

Save the archives for the steps you want to run in `downloads/`. The preparation command checks each archive
against its SHA-256 in [`release_artifacts.json`](release_artifacts.json).
The [Google Drive mirror for benchmark-v3](https://drive.google.com/drive/folders/1TeWMPAtsaydiUexxCRe_WHp3CDk98-fC)
contains the same two versioned archives, their extracted trees and the benchmark reports.

| Step | Archive | Contents |
| --- | --- | --- |
| Benchmark evaluation and contact cases | [`adabind_manuscript_benchmark_v3.zip`](https://github.com/MarkusKhoa/AdaBind_Project/releases/download/benchmark-v3/adabind_manuscript_benchmark_v3.zip) | Development and test residue scores, official labels and folds, and comparator test scores |
| Metal checkpoint example | [`adabind_metal_checkpoints_v2.zip`](https://github.com/MarkusKhoa/AdaBind_Project/releases/download/benchmark-v3/adabind_metal_checkpoints_v2.zip) | Five fold checkpoints, the decision threshold, a structure, embeddings and reference scores |
| Raw benchmark data | [`AdaBind_data_v1.tar.gz` on Zenodo](https://zenodo.org/records/25557921) | Benchmark labels, official folds, DNA/RNA annotations and ESMFold structures |

### Recalculate the benchmark tables and figures

```bash
python scripts/prepare_release.py --tier manuscript --source downloads --destination data/release
python scripts/reproduce_manuscript.py --base data/release/benchmark --out results/manuscript
```

The evaluator checks residue identities, labels, official folds and development thresholds before scoring.
The full run uses 10,000 protein bootstrap draws with seed 2026 and writes the benchmark tables, paired
AUPRC differences, sensitivity analyses and figures. Add `--boot 20 --no-figures` to check point estimates
and inputs quickly. [`manuscript_profile.json`](manuscript_profile.json) records the frozen prediction profiles,
thresholds, file checksums and table reference values.

AUPRC and AUROC are pooled across residues. For all four AdaBind tasks, thresholds maximise pooled MCC
on out-of-fold DevSet1010 scores over 100 thresholds from 0.10 to 0.99. Reported thresholded metrics are
averaged over proteins with at least one labelled or predicted positive residue. The output
`metal_threshold_sensitivity.csv` compares the development F1 and MCC operating points.
The benchmark DNA and RNA predictors use ESM-2, ESM-IF1 and patch descriptors.
One exact sequence appears in both test sets. The pooled results
retain the benchmark split membership, and the evaluator also reports sensitivity to exact-sequence duplicates.

### Run the metal checkpoint example on CPU

```bash
python scripts/prepare_release.py --tier inference --source downloads --destination data/release
python scripts/check_release.py --strict --tier inference --base data/release
python scripts/infer_manuscript.py --base data/release/final_model
```

The example tests all five metal checkpoints on one protein with an ESMFold structure and saved embeddings.
It uses the metal threshold of 0.9540 selected by development MCC.
It checks a maximum absolute error of `0.0001` against the archived inference output and `0.001` against the
frozen benchmark scores, with identical calls at the decision threshold. The benchmark evaluator uses the
archived predictions for all four ligand classes.

### Re-score the structure-supported contact examples

Use the [curated contact mappings](assets/cases/verified_contacts.csv) and the extracted benchmark archive.

```bash
python scripts/reproduce_cases.py --base data/release/benchmark \
  --contacts assets/cases/verified_contacts.csv --out results/manuscript/cases
```

The script writes whole-protein AUPRC, contact ranks and contact recovery at the matched top-`N` inspection budgets.

### Validate the raw archive

```bash
python scripts/prepare_release.py --tier raw --source downloads --destination data/release
python scripts/check_release.py --strict --tier raw --base data/release
```

The Zenodo tarball is the input to this check. It includes the official fold assignments and documents the
four development entries excluded from the model runs because a matching structure was unavailable.
Additional inputs, including exact-chain PDBs and links to historical caches and foundation-model weights,
are indexed in [`release_artifacts.json`](release_artifacts.json) and the
[AdaBind Drive source folder](https://drive.google.com/drive/folders/1p1otDOkwUxQbG6PBc3XxNF9dOyHcbRHW).

### Train the manuscript profiles

The training entry point fits the locked AdaBind profiles on the official development folds. It writes
new checkpoints to the local run directory you choose. Download the training archive parts from
the [versioned training inputs](https://drive.google.com/drive/folders/1pocJE9lPZ97W4lB4X8jkVZdHuYuVo98Q)
into `downloads/`, alongside the raw and exact-chain PDB archives named in the release manifest.

```bash
python scripts/prepare_release.py --tier training --source downloads --destination data/release
python scripts/reproduce_training.py --base data/release --work data/release/training_bundle \
  train --run results/retrained --task all
python scripts/reproduce_training.py --base data/release --work data/release/training_bundle \
  evaluate --run results/retrained --task all --benchmark data/release/benchmark
```

Prepare the manuscript tier as above to supply the reference benchmark for evaluation. Use
`--task metal --fold 1 --seed 42` for a single-fold run. The training input checks cover protein
and residue order, feature dtypes, candidate memberships and file checksums. To rebuild features, use the
`prepare` subcommand with `--structures data/release/shared_exact_pdb_v1`. Rebuilding ESM-IF1 requires the
[ESM-IF1 embedding environment](scripts/esmif_embed.py). The archive supplies embeddings for checkpoint replay and retraining.

## Repository

`src/pbind/` contains the package, `scripts/` the command-line workflows, `tests/` the automated checks and
`assets/` the overview figure and contact mappings. The package is released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff)
for citation metadata and the [issue tracker](https://github.com/MarkusKhoa/AdaBind_Project/issues) for support.
