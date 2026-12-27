# AdaBind

AdaBind predicts protein residues that bind metal ions, small molecules, DNA and RNA. It combines ESM-2 and ESM-IF1 embeddings with atom-level coordination descriptors for metal ions and with candidate-region hypergraphs for small molecules and nucleic acids.

![AdaBind overview](assets/figures/figure1_overview.png)

## Installation

Clone the repository and create the environment with Anaconda or Miniconda.

```bash
git clone https://github.com/MarkusKhoa/AdaBind_Project.git
cd AdaBind_Project
conda env create -f environment.yml
conda activate AdaBind
mkdir -p downloads
```

## Data and models

| Source | Contents |
| --- | --- |
| Zenodo benchmark dataset | Labels, official folds, ESMFold structures, and AdaBind and comparator residue scores |
| [Google Drive model resources](https://drive.google.com/drive/folders/1-fjPhoWX-IyOwHzpxwcEibBbjTyL29Gr) | Trained checkpoints, an inference example, exact-chain structures, precomputed features, candidate caches and foundation-model weights |

Save the archives for your workflow in `downloads/`. The preparation command verifies SHA-256 checksums from [the artifact manifest](release_artifacts.json) before extraction.

## Benchmark evaluation

Download `adabind_benchmark_predictions.zip` and run the evaluator. It regenerates performance tables, paired confidence intervals and figures from the deposited predictions for all four ligand classes.

```bash
python scripts/prepare_release.py --tier benchmark --source downloads --destination data/release
python scripts/evaluate_benchmark.py --base data/release/benchmark --out results/benchmark
```

## Inference

Download `adabind_checkpoints.zip` from Google Drive. The bundled CPU example reproduces metal-ion residue scores from five fold checkpoints using a supplied structure and embeddings.

```bash
python scripts/prepare_release.py --tier inference --source downloads --destination data/release
python scripts/run_inference.py --base data/release/checkpoints
```

## Training

See [Reproducibility](REPRODUCIBILITY.md) for the training commands, input validation and evaluation protocol. The training workflow fits the four ligand-specific predictors on the official development folds and writes new checkpoints to a local output directory.

## Citation

See [CITATION.cff](CITATION.cff) for software citation metadata. AdaBind is distributed under the [MIT License](LICENSE).
