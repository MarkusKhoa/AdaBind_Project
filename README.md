# AdaBind

AdaBind predicts protein residues that bind metal ions, small molecules, DNA and RNA. The public implementation
combines ligand-specific structural descriptors with a residue-to-candidate hypergraph model.

![AdaBind overview](assets/figures/figure1_overview.png)

## Core contributions

- **Metal coordination model** uses atom-level donor chemistry and geometry with ESM-2 and ESM-IF1 embeddings.
- **Candidate-context model** represents label-free pockets and surface patches as hyperedges and returns group context to
  each residue through attention message passing.
- **Multi-scale refinement** evaluates the same candidate-context architecture with pockets or patches generated at
  several spatial scales.
- **Locked inference profile** averages the fixed fold and seed predictions selected on DevSet1010 before evaluating
  the two test sets.

The Python package remains `pbind` for compatibility. The active pipeline modules use descriptive names for the core
candidate hypergraph, message-context ablation, multi-scale models and locked inference profile.

## Quickstart

```bash
git clone https://github.com/MarkusKhoa/AdaBind_Project.git
cd AdaBind_Project
bash scripts/quickstart.sh data/AdaBind_data_v1.tar.gz
```

The command creates or updates the `AdaBind` Conda environment, installs the package, validates the release layout,
runs the dataset and language audits, checks the release tiers, runs Ruff and executes the synthetic test suite.

## Installation

```bash
conda env create -f environment.yml
conda activate AdaBind
python -m pip install -e ".[all,dev]"
```

The supported environment uses Python 3.11. ESM-2 and the optional foundation-model inputs are downloaded or supplied
separately. Benchmark structures are distributed with the data release.

## Data and release artifacts

The organized reproduction artifacts are available in the [AdaBind Drive release folder](https://drive.google.com/drive/folders/1p1otDOkwUxQbG6PBc3XxNF9dOyHcbRHW).

The release contains the raw benchmark inputs, frozen checkpoints, feature artifacts, baseline prediction files and
foundation-model sources. Large files are kept outside GitHub and are identified by checksums in the release manifest.
The stable archive map and Drive file identifiers are recorded in [`release_artifacts.json`](release_artifacts.json).

The Drive release uses a canonical extracted layout together with archive copies. Reviewers can download the archive
for the tier they need, verify its SHA-256 checksum, and extract it into a staging directory. The training tier also
requires the linked feature-store, cache and foundation-model folders because those sources are larger than the public
archive copies.

Set the data root explicitly when it is outside the repository:

```bash
export PBIND_BASE=/path/to/zenodo_adabind_data_v1
python scripts/check_setup.py --base "$PBIND_BASE"
python scripts/check_release.py --base "$PBIND_BASE"
```

Use the release helper to inspect or prepare a local tier:

```bash
python scripts/prepare_release.py --tier inference --source /path/to/downloads --destination /path/to/release
python scripts/prepare_release.py --tier training --source /path/to/downloads --destination /path/to/release --check-only
```

The helper validates archive hashes and expected extraction roots. It does not alter Git-tracked files.

## Reproducing reported results

The shortest path evaluates the frozen release models. Training from raw inputs requires the feature artifacts and the
foundation-model settings described in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

```bash
python scripts/run_pipeline.py small --stages locked_models
python scripts/run_pipeline.py nuclear --stages locked_models
python scripts/infer_metal.py --split TestSet300
python scripts/infer_metal.py --split TestSetNew46
```

The benchmark evaluator uses the same residue ordering, thresholds and protein-level bootstrap protocol for AdaBind and
frozen comparator predictions.

## Model entrypoints

```python
from pbind import Predictor

predictor = Predictor("data/final_model", weights_dir="model_weights", profile="final")
result = predictor.predict(sequence, "small", pdb=esmfold_pdb_text)
```

The supported task names are `metal`, `nuclear` and `small`. The `nuclear` task is the merged DNA/RNA benchmark output.

## Evaluation protocol

DevSet1010 is used for fitting, model selection, ensemble-weight selection and threshold selection. TestSet300 and
TestSetNew46 are evaluated after those choices are fixed. The external sets include a documented exact-sequence overlap,
so pooled external estimates are interpreted as benchmark estimates rather than fully independent replication.

## Repository layout

```text
src/pbind/       public Python package
scripts/         release, inference and evaluation entrypoints
tests/           synthetic regression tests
assets/figures/  manuscript overview figure
environment.yml  supported Conda environment
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the compact release checklist. Open installation and reproduction
reports through the [GitHub issue tracker](https://github.com/MarkusKhoa/AdaBind_Project/issues).

## License and citation

Released under the [MIT License](LICENSE). Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
