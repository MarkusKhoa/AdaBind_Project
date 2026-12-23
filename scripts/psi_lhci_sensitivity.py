#!/usr/bin/env python
"""Sensitivity analysis: TestSetNew46 small-molecule benchmark with and without the three PSI-LHCI chains.

The Pisum sativum PSI-LHCI chains Q32904 (Lhca3), E1C9L3 (PsaK) and P17227 (PsaI) carry 143 of the 425
small-molecule-binding residues of TestSetNew46 (34%). This script reports, for every small-molecule model
(AdaBind, bindNode24, bindEmbed21DL, P2Rank, AF2BIND), pooled AUPRC and AUROC on the full set and without these chains,
plus AdaBind-minus-model paired differences. Protein-level bootstrap, B = 10,000, seed 2026, the same resampling as
finalize_metrics.py. No model is retrained: the saved predictions are re-scored.

    python scripts/psi_lhci_sensitivity.py [--boot 10000] [--out reports/psi_lhci]

Gate: the pooled AUPRC on the full set must reproduce the manuscript values (AdaBind 0.472, bindNode24 0.381,
bindEmbed21DL 0.316, P2Rank 0.227, AF2BIND 0.181) to three decimals; nothing is written otherwise.
Outputs (reports/ is git-ignored): psi_lhci_sensitivity.csv (long), psi_lhci_table_{AUPRC,AUROC}.csv, psi_lhci_table.md
(mean ± SD, SD of the bootstrap replicates), paired_diff.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import finalize_metrics as FM  # noqa: E402
from af2bind_compare import P2_TEST, af2bind_column, paired_curve  # noqa: E402
from p2rank_baseline import load_p2rank  # noqa: E402

PSI_LHCI = ["Q32904", "E1C9L3", "P17227"]
SPLIT = "TestSetNew46"
LABEL = "y_small_binding"
BASELINE_THRESHOLD = 0.5
EXTRA_THR = {"P2Rank": 0.4586, "AF2BIND": 0.4901010101010101}
ORDER = ["AdaBind", "bindNode24", "bindEmbed21DL", "P2Rank", "AF2BIND"]
MANUSCRIPT_FULL_AUPRC = {"AdaBind": 0.472, "bindNode24": 0.381, "bindEmbed21DL": 0.316, "P2Rank": 0.227, "AF2BIND": 0.181}
FULL, EXCL = "Full TestSetNew46", "Excluding PSI-LHCI"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", default=str(ROOT / "reports/finalize_results/predictions/test_residue_predictions.csv.gz"))
    ap.add_argument("--finalize", default=str(ROOT / "reports/finalize_results"))
    ap.add_argument("--out", default=str(ROOT / "reports/psi_lhci"))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    pred = pd.read_csv(args.pred)
    pred["prot_id"] = pred.prot_id.astype(str)
    pred["p_AF2BIND"] = af2bind_column(pred)
    pred["p_P2Rank"] = load_p2rank(P2_TEST, pred)
    thr_ada = json.loads((Path(args.finalize) / "manifest.json").read_text())["thresholds"]["small"]
    cols = {"AdaBind": ("p_small__AdaBind", thr_ada), "bindNode24": ("p_small__bindNode24", BASELINE_THRESHOLD),
            "bindEmbed21DL": ("p_small__bindEmbed21DL", BASELINE_THRESHOLD),
            "P2Rank": ("p_P2Rank", EXTRA_THR["P2Rank"]), "AF2BIND": ("p_AF2BIND", EXTRA_THR["AF2BIND"])}

    t46 = pred[pred.split == SPLIT]
    missing = set(PSI_LHCI) - set(t46.prot_id)
    if missing:
        print(f"error: chains not in {SPLIT}: {sorted(missing)}", file=sys.stderr)
        return 1
    n_c, n_all = int(t46[t46.prot_id.isin(PSI_LHCI)][LABEL].sum()), int(t46[LABEL].sum())
    print(f"PSI-LHCI chains {PSI_LHCI}: {n_c} of {n_all} positives ({n_c / n_all:.1%}); "
          f"{int(t46.prot_id.isin(PSI_LHCI).sum())} of {len(t46)} residues")

    rows, diffs = [], []
    for label, sub in ((FULL, t46), (EXCL, t46[~t46.prot_id.isin(PSI_LHCI)])):
        sub = sub.reset_index(drop=True)
        y = sub[LABEL].to_numpy()
        prot = pd.factorize(sub.prot_id)[0]
        models = {m: (sub[c].to_numpy(), t) for m, (c, t) in cols.items()}
        for r in FM.score(y, prot, models, args.boot, args.seed):
            if r["metric"] in ("AUPRC", "AUROC"):
                rows.append({"evaluation": label, "n_protein": int(prot.max()) + 1, "n_positive": int(y.sum()),
                             "n_residue": len(y), **{k: r[k] for k in ("method", "metric", "value", "sd", "ci_lo", "ci_hi")}})
        for m in ORDER[1:]:
            for r in paired_curve(y, prot, models["AdaBind"][0], models[m][0], args.boot, args.seed):
                diffs.append({"evaluation": label, "comparison": f"AdaBind - {m}", **r})
    long = pd.DataFrame(rows)

    full = long[(long.evaluation == FULL) & (long.metric == "AUPRC")].set_index("method").value
    bad = {m: (round(float(full[m]), 3), v) for m, v in MANUSCRIPT_FULL_AUPRC.items() if round(float(full[m]), 3) != v}
    if bad:
        print(f"GATE FAILED (recomputed, manuscript): {bad}", file=sys.stderr)
        return 1
    print("gate passed: full-set pooled AUPRC reproduces the manuscript values")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "psi_lhci_sensitivity.csv", index=False)
    pd.DataFrame(diffs).to_csv(out / "paired_diff.csv", index=False)
    md = [f"# {SPLIT}, small-molecule binding, with and without PSI-LHCI chains ({', '.join(PSI_LHCI)}); mean ± SD\n"]
    for metric in ("AUPRC", "AUROC"):
        d = long[long.metric == metric].assign(cell=lambda x: [f"{v:.3f} ± {s:.3f}" for v, s in zip(x.value, x.sd)])
        w = d.pivot(index="evaluation", columns="method", values="cell")[ORDER].loc[[FULL, EXCL]]
        w.index.name = f"pooled {metric}"
        w.to_csv(out / f"psi_lhci_table_{metric}.csv", encoding="utf-8-sig")
        md += [f"\n## Pooled {metric}\n", "| evaluation | " + " | ".join(ORDER) + " |", "|---|" + "---|" * len(ORDER)]
        md += [f"| {i} | " + " | ".join(w.loc[i]) + " |" for i in w.index]
    (out / "psi_lhci_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("\npaired differences AdaBind - model:")
    print(pd.DataFrame(diffs).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
