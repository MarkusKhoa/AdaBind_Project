# AdaBind

AdaBind predicts protein residues that bind metal ions, small molecules, DNA and RNA.

![AdaBind overview](assets/figures/figure1_overview.png)

- **Metal coordination** combines atom-level donor chemistry and geometry with ESM-2 and ESM-IF1 in a residue classifier.
- **Candidate-context hypergraphs** represent label-free pockets and surface patches as groups of residues. Gated message passing gives each residue the context of the candidate regions it belongs to.

## Reproduce the benchmark

1. Clone the repository and create the Conda environment.

   ```bash
   git clone https://github.com/MarkusKhoa/AdaBind_Project.git
   cd AdaBind_Project
   conda env create -f environment.yml
   conda activate AdaBind
   ```

2. Download [`adabind_manuscript_benchmark_v1.zip`](https://drive.google.com/file/d/1sRi9C2lBuLuPSGfpHKa-QnOBE9xbnMH4/view)
   into `downloads/`. Verify and extract it.

   ```bash
   python scripts/prepare_release.py --tier manuscript --source downloads --destination data/release
   ```

3. Recreate the benchmark tables, paired comparisons and figures from frozen residue scores.

   ```bash
   python scripts/reproduce_manuscript.py --base data/release/benchmark --out results/manuscript
   ```

The reported AUPRC is pooled across residues. The evaluator verifies residue identities, label vectors and development
folds before scoring. [REPRODUCIBILITY.md](REPRODUCIBILITY.md) covers the verified metal-checkpoint example, raw data
and the training inputs. All archives are listed in [`release_artifacts.json`](release_artifacts.json) and available
from the [AdaBind Drive folder](https://drive.google.com/drive/folders/1p1otDOkwUxQbG6PBc3XxNF9dOyHcbRHW).

## Repository

`src/pbind/` contains the package, `scripts/` the command-line workflows, `tests/` the automated checks and
`assets/` the overview figure. The package is released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff)
for citation metadata and the [issue tracker](https://github.com/MarkusKhoa/AdaBind_Project/issues) for support.
