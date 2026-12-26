# Reproducibility

[`manuscript_profile.json`](manuscript_profile.json) records the frozen prediction profiles, thresholds, file hashes,
and reference values in the manuscript. [`release_artifacts.json`](release_artifacts.json) maps the extraction tiers
to archive names, Drive identifiers and SHA-256 checksums.

| Tier | Inputs | Verified operation |
| --- | --- | --- |
| Manuscript | [Benchmark ZIP](https://drive.google.com/file/d/1sRi9C2lBuLuPSGfpHKa-QnOBE9xbnMH4/view) | Re-score frozen metal, small-molecule, DNA and RNA predictions on the benchmark. The ZIP includes the labels, folds and comparators. |
| Inference | [Metal checkpoints ZIP](https://drive.google.com/file/d/1sT-HiajumFGD-D5rRe9wQDTLE8UznEBR/view) | Run the five metal checkpoints on an ESMFold structure and archived embeddings on CPU. |
| Raw | [Benchmark input archive](https://drive.google.com/file/d/12B_NYtVvVPpWgzWe0mwucipjVyj4HDcy/view) | Inspect benchmark labels, official folds and ESMFold structures. |
| Training | Raw inputs and normalized structures, task caches, feature stores and model weights | Training requires the matching implementation and configurations for each historical run. The current release verifies the raw inputs and provides the links below. |

## Manuscript outputs

Follow the [README](README.md) to install and run the evaluator. A full run draws 10,000 protein bootstrap samples
with seed 2026 and produces `benchmark_metrics.csv`, `paired_auprc.csv`, `curves.csv`, `per_protein.csv` and
`sensitivity_metrics.csv`. The figures are generated from the same scores. `--boot 20 --no-figures` runs a quick
check of point estimates and input integrity. Pooled AUPRC and AUROC are computed across residues. Thresholded
metrics average proteins with at least one labelled or predicted positive residue. DNA and RNA use the archived
label-specific scores. The merged-label model provides the development comparison.

One exact sequence appears in both test tables. Pooled results retain the published split membership. The raw archive
includes the official fold metadata and the four development entries excluded by the model runs because a matching
structure was unavailable.

## Checkpoint inference

Download the metal ZIP to `downloads/` before running these commands in the same Conda environment.

```bash
python scripts/prepare_release.py --tier inference --source downloads --destination data/release
python scripts/check_release.py --strict --tier inference --base data/release
python scripts/infer_manuscript.py --base data/release/final_model
```

The installation example compares the output with the archived metal predictor output and the frozen benchmark
scores for one protein. The maximum absolute tolerances are 0.0001 and 0.001 respectively, with identical
threshold calls for the benchmark comparison. Small molecule, DNA, RNA and merged-label results use the
frozen-prediction workflow described above.

## Raw data and training inputs

The [Drive release](https://drive.google.com/drive/folders/1p1otDOkwUxQbG6PBc3XxNF9dOyHcbRHW) contains archives
and extracted directories. The training archive tier stages the raw data and exact-chain structures. Feature stores,
task caches and foundation models are linked from the archive manifest. `check_release.py --strict --tier raw`
validates the extracted labels, folds and structure files. `--tier training` checks prerequisites and will report
an incomplete tier until the full training recipe and inputs are available. The manuscript evaluator only reads
frozen scores and never starts training.

The manuscript cites [Zenodo record 24065041](https://zenodo.org/records/24065041) for archival deposition. The
download links above and the versioned checksums identify the artifacts used by this GitHub workflow.

## Structure-supported contact examples

The supplementary source files contain the mapped experimental contacts in
\`figures/data/dual_binding_cases/verified_contacts.csv\`. Re-score them with the same frozen predictions:

\`\`\`bash
python scripts/reproduce_cases.py --base data/release/benchmark --contacts /path/to/verified_contacts.csv \
  --out results/manuscript/cases
\`\`\`

The output includes whole-protein AUPRC, contact ranks and recovery at the matched top-\(N\) inspection budgets.
The adjacent supplementary plotting scripts render the contact matrices and the PLA2G10 structure comparison
from those scores and the archived experimental coordinates.
