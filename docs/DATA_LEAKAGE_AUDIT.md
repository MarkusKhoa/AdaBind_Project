# Data-leakage and evaluation audit

This document records the safeguards used for the reported AdaBind results. It is part of the local review package and
should be updated whenever a dataset, checkpoint, selection rule or evaluation script changes.

## Split isolation

- DevSet1010 is used for fitting, cross-validation, feature scaling, model selection, ensemble-weight selection and
  threshold selection.
- TestSet300 and TestSetNew46 are evaluated only after the reported configurations and thresholds are fixed.
- Candidate pockets and surface patches are generated from sequences and predicted structures without binding labels.
- Feature standardisation is fitted on the training folds only.
- Test-set predictions are loaded from frozen artifacts for the reported tables. They are not used to choose a model.
- The release-level exact-sequence audit found one sequence shared by TestSet300 and TestSetNew46
  (`P62799/P62801` and `P62805`) and one duplicate pair within TestSet300 (`P84229/P84233`). These records remain
  test-only, so they do not create train-test label leakage, but pooled external estimates are not sequence-independent.
  The manuscript now reports TestSetNew46 as a time-split external set with this limitation rather than calling the
  pooled benchmark fully independent.
- Removing all but one protein from each exact-sequence duplicate group and rescoring frozen predictions changed pooled
  AdaBind AUPRC from 0.408 to 0.409 for metal, 0.501 to 0.502 for small molecules, 0.459 to 0.458 for DNA and
  0.190 to 0.193 for RNA. No model was retrained and no threshold was retuned.

## Label construction

- The original BioLiP residue masks are retained for the main tasks.
- Residues without a BioLiP annotation are treated as negatives. This is an evaluation convention and does not prove
  that those residues cannot bind.
- DNA and RNA labels use the BioLiP2 ligand class assigned at the protein level. Proteins assigned to both classes
  contribute the original nucleic-acid mask to both targets. Residue-level BioLiP2 mappings are audit information and
  are not used to relabel the benchmark.
- Six development proteins with unresolved nucleic-acid class are masked from DNA and RNA training and evaluation.

## Selection audit

- Ensemble weights are selected by cross-fitting development out-of-fold predictions.
- Decision thresholds are selected from development out-of-fold predictions.
- Test-set AUPRC, confidence intervals and threshold metrics are reported after selection and do not enter selection.
- Historical exploratory notebooks may contain stored external evaluation tables, but the current decision cells use
  development-only selection. No test-based fallback is part of the reported protocol.

## External validation caveats

- TestSetNew46 contains few positive proteins for metal, DNA and RNA tasks.
- Three small-molecule chains originate from one PSI-LHCI complex. The reported sensitivity analysis removes these
  chains without retraining or re-thresholding.
- Protein-level bootstrap is the primary uncertainty estimate. It does not model dependence among chains from the same
  structural complex or variation among independently trained models.

## Reproduction checks

Run these commands inside the `AdaBind` Conda environment:

```bash
python scripts/audit_language.py --root .
python scripts/audit_dataset_integrity.py --root data/zenodo_adabind_data_v1
python scripts/check_setup.py
python -m pytest -q tests/
```

The final prediction manifest, model manifest and data release manifest must be archived with the manuscript release.
