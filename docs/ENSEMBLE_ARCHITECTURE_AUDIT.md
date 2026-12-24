# Ensemble and architecture audit

This audit separates the contribution of the task-specific representations and architectures from the contribution of
the final probability ensembles. It uses the saved per-member predictions listed in `data/drive_inputs/SOURCES.json`
and the locked weights in the task-specific `FINAL_DECISION.json` files. A single member already averages its five
official fold-trained checkpoints. A `bag3` member additionally averages seeds 0, 1 and 2.

The development values below are fold-mean AUPRC values on the five official DevSet1010 folds. Test values are pooled
residue-level AUPRC values on the frozen predictions. The final ensemble weights were selected on development
predictions only.

## Small molecules

| Predictor | Dev fold mean | TestSet300 | TestSetNew46 |
|---|---:|---:|---:|
| V1, ESM-2 and pocket descriptors | 0.3976 | 0.4403 | 0.4242 |
| V1, ESM-2 + ESM-IF1 | 0.4602 | 0.4865 | 0.4697 |
| MS, ESM-2 and pocket descriptors | 0.3928 | 0.4420 | 0.4196 |
| V1, ESM-2 + ESM-IF1 + ProtT5, three-seed bag | 0.4795 | 0.4977 | 0.4684 |
| MS, ESM-2 + ESM-IF1 + ProtT5, three-seed bag | 0.4794 | 0.4990 | 0.4729 |
| Locked final ensemble, weights 0.1 / 0.1 / 0.4 / 0.4 | 0.4865 | 0.5041 | 0.4716 |

Adding ESM-IF1 to V1 raises AUPRC by 0.0625 on the development folds, 0.0462 on TestSet300 and 0.0455 on TestSetNew46.
The single available V1 comparison with ProtT5 uses the same seed and gives 0.4602, 0.4865 and 0.4697 without ProtT5
versus 0.4645, 0.4889 and 0.4571 with ProtT5. The three-seed augmented values also include seed averaging, so their
difference cannot be assigned to ProtT5 alone. The final mixture adds 0.0051 AUPRC over the strongest augmented member
on TestSet300 and slightly decreases AUPRC on TestSetNew46 relative to that member. The development cross-fitted
ensemble score is 0.4852, compared with 0.4825 for the augmented pair alone.

## Merged nucleic-acid task

| Predictor | Dev fold mean | TestSet300 | TestSetNew46 |
|---|---:|---:|---:|
| V1, ESM-2 and patch descriptors | 0.5019 | 0.4323 | 0.1226 |
| MS, ESM-2 and patch descriptors | 0.4847 | 0.4189 | 0.1288 |
| V1, ESM-2 + ESM-IF1 + ProtT5, three-seed bag | 0.5431 | 0.4796 | 0.1143 |
| MS, ESM-2 + ESM-IF1 + ProtT5, three-seed bag | 0.5430 | 0.4760 | 0.1145 |
| Locked final ensemble, weights 0.2 / 0 / 0.4 / 0.4 | 0.5581 | 0.4799 | 0.1182 |

The augmented representation produces the main development gain. The final mixture changes the TestSet300 value by
0.0003 relative to the strongest augmented member and is not a meaningful explanation for the benchmark advantage.

## DNA and RNA

These models use two augmented patch-hypergraph members. The single architecture variants and the final mixtures are
nearly identical on TestSet300, while the final mixture is lower than the V1 member on TestSetNew46 for DNA and RNA.

| Task and predictor | Dev fold mean | TestSet300 | TestSetNew46 |
|---|---:|---:|---:|
| DNA V1 bag | 0.3805 | 0.4724 | 0.2792 |
| DNA MS bag | 0.3759 | 0.4732 | 0.2168 |
| DNA final ensemble, weights 0.5 / 0.5 | 0.3877 | 0.4754 | 0.2678 |
| RNA V1 bag | 0.5663 | 0.3427 | 0.0294 |
| RNA MS bag | 0.5633 | 0.3373 | 0.0277 |
| RNA final ensemble, weights 0.65 / 0.35 | 0.5697 | 0.3430 | 0.0289 |

The large comparison gains for DNA and RNA therefore arise from the label-specific training target and the augmented
patch-hypergraph formulation. Probability averaging contributes very little to the test-set point estimates.

## Metal ions

The metal model is a single MLP configuration averaged over five fold-trained checkpoints. It does not combine V1, MS,
or multiple task-specific architectures. The development ablation gives the following AUPRC values.

| Representation | Dev fold mean |
|---|---:|
| ESM-2 only | 0.402 |
| ESM-2 + ESM-IF1 | 0.422 |
| ESM-2 + coordination descriptors | 0.459 |
| ESM-2 + coordination descriptors + ESM-IF1 | 0.470 |

The metal advantage is therefore associated with coordination descriptors and the structure-conditioned embedding in a
common MLP. Fold averaging stabilizes the estimate but does not supply a diverse architecture ensemble.

## Audit conclusion

The reported highest-performing AdaBind rows are ensemble outputs, so the exact numbers cannot be described as the
performance of one architecture without qualification. The available ablations and per-member predictions show that
the dominant source of improvement is the ligand-specific representation and architecture. Ensemble averaging provides
a modest development gain and a small or dataset-dependent test-set change. The manuscript should therefore describe
AdaBind as a task-specific architecture with a locked ensemble inference protocol, and should avoid attributing the full
benchmark gain to ensembling alone.

The per-member prediction files used for this audit are external Drive artifacts. Their paths, file sizes and SHA-256
digests are recorded in `data/drive_inputs/SOURCES.json` and the release manifest.
