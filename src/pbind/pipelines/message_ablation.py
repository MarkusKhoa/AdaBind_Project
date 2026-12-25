"""Matched message-context ablations with protein-balanced loss.

nuclear: NA_SURFTOPO16 re-lock -> selective multi-scale patches -> {NoPatch,Patch} x {BCE,HardNeg}
small:   pocket-coverage audit -> baseline pockets -> {No,Mean,Cross}Pocket x {BCE,HardNeg}
"""
from __future__ import annotations

from dataclasses import replace

import pandas as pd

from ..constants import DEV, EXTERNAL_SPLITS
from ..data.loading import concat_labels
from ..evaluation.metrics import binary_metrics
from ..evaluation.selection import complexity_lock
from ..evaluation.thresholds import best_mcc_threshold
from ..groups.bank import coverage_enrichment
from ..reporting.baselines import baseline_compact_rows, load_baselines
from ..reporting.predictions import save_residue_predictions
from ..training.datasets import GroupProteinDataset, make_group_collate
from ..training.group_cv import predict_group_ensemble, run_group_cv
from ..training.modalities import modality_dims, modality_spec
from ..utils.cache import PredictionCache, save_json, save_table, states_fingerprint
from .features import build_features, group_bank
from .screens import gear_screen, representation
from .core_hypergraph import external_evaluation, modalities
from .workspace import Workspace


def _root(ws: Workspace, *parts):
    return ws.paths.results_dir(ws.task.message_ablation.run_root, *parts)


def ablation_representation(ws: Workspace) -> dict:
    """Re-lock the nuclear representation when surface topology is available."""
    if "message_ablation_representation" in ws.state:
        return ws.state["message_ablation_representation"]
    spec = ws.task.message_ablation
    if spec.relock_grid is None:
        rep = representation(ws)
        modalities_spec, dims = modalities(ws)
        out = {"representation": rep["representation"], "blocks": rep["blocks"], "modalities": modalities_spec, "dims": dims}
    else:
        build_features(ws, families=[spec.relock_feature_family])
        cv, folds = gear_screen(ws, spec.relock_grid, spec.relock_run_version, reference=None)
        save_table(_root(ws) / "representation_cv.csv", cv)
        save_table(_root(ws) / "representation_folds.csv", folds)
        name = str(cv.iloc[0].representation)
        blocks = list(spec.relock_grid[name])
        spec = modality_spec(blocks, spec.modality_groups)
        dims = modality_dims(ws.ctx, DEV, spec, str(ws.dev.iloc[0].prot_id))
        out = {"representation": name, "blocks": blocks, "modalities": spec, "dims": dims,
               "dev_cv_auprc": float(cv.iloc[0].CV_AUPRC)}
        save_json(_root(ws) / "locked_representation.json", {k: v for k, v in out.items() if k != "dims"})
        print("MESSAGE ABLATION LOCKED REPRESENTATION:", name, blocks, "| modalities:", spec)
    ws.state["message_ablation_representation"] = out
    return out


def pocket_coverage_audit(ws: Workspace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Does the label-free generator enrich true binding residues? (Dev only)"""
    bank = group_bank(ws, ws.task.message_ablation.bank)
    audit, per = coverage_enrichment(bank, ws.dev, ws.label, DEV)
    save_table(_root(ws) / f"current_{ws.task.group}_candidate_audit.csv", audit)
    save_table(_root(ws) / f"current_{ws.task.group}_positive_protein_audit.csv", per)
    return audit, per


def _meta(ws, rep, variant):
    spec = ws.task.message_ablation
    if spec.relock_grid is not None:  # nuclear convention
        return {"code_version": spec.code_version, "representation": rep["representation"], "blocks": rep["blocks"]}
    cfg = spec.variants[variant]  # small convention
    return {"code_version": spec.code_version, "message_mode": cfg["mode"], "hardneg": cfg["hardneg"]}


def message_ablation(ws: Workspace, variants=None, force: bool = False) -> dict:
    spec = ws.task.message_ablation
    rep = ablation_representation(ws)
    bank = group_bank(ws, spec.bank)
    collate = make_group_collate(bank.feat_dim)
    results = {}
    for variant in list(variants or spec.variants):
        cfg = spec.variants[variant]
        print("\n" + "=" * 88 + f"\nMESSAGE ABLATION: {variant}\n" + "=" * 88)
        loss = replace(spec.loss, hardneg=cfg["hardneg"])
        results[variant] = run_group_cv(
            variant, lambda v=variant: ws.task.make_message_ablation_model(v, rep["dims"], bank.feat_dim),
            lambda df: GroupProteinDataset(ws.ctx, DEV, df, rep["modalities"], bank, ws.label), collate,
            ws.dev, ws.folds, ws.label, _root(ws, "states", variant), _meta(ws, rep, variant), spec.train, loss,
            ws.device, force, name_key="variant", report_gate=True)
    summary = (pd.DataFrame([r.summary for r in results.values()])
               .sort_values("CV_AUPRC_mean", ascending=False).reset_index(drop=True))
    save_table(_root(ws) / "message_ablation_cv_summary.csv", summary)
    save_table(_root(ws) / "message_ablation_cv_folds.csv", pd.concat([r.folds for r in results.values()]))
    score = {k: r.score for k, r in results.items()}
    ablation = pd.DataFrame([{"comparison": lbl, "delta_AUPRC": score[a] - score[b]}
                             for lbl, a, b in spec.ablation if a in score and b in score])
    save_table(_root(ws) / "matched_ablation.csv", ablation)
    locked, locked_score = complexity_lock([(v, score[v]) for v in spec.complexity if v in score])
    print("MESSAGE ABLATION LOCKED:", locked, round(locked_score, 5))
    ws.state["message_ablation"] = {"summary": summary, "ablation": ablation, "results": results, "locked": locked,
                      "locked_score": locked_score, "bank": bank, "collate": collate}
    return ws.state["message_ablation"]


def message_ablation_external(ws: Workspace) -> pd.DataFrame:
    """External confirmation of the development-locked message-context variant."""
    st = ws.state.get("message_ablation") or message_ablation(ws)
    rep = ablation_representation(ws)
    name, res, bank = st["locked"], st["results"][st["locked"]], st["bank"]
    thr, _ = best_mcc_threshold(concat_labels(ws.dev, ws.label), res.oof)
    cache = PredictionCache(_root(ws, "prediction_cache"))
    tag = states_fingerprint(_root(ws, "states", name))
    rows = []
    for split in EXTERNAL_SPLITS:
        df = ws.splits[split]
        y = concat_labels(df, ws.label)
        ds = GroupProteinDataset(ws.ctx, split, df, rep["modalities"], bank, ws.label)
        p = cache.get_or_compute(name, split, len(y), lambda: predict_group_ensemble(
            lambda: ws.task.make_message_ablation_model(name, rep["dims"], bank.feat_dim), res.states, ds, st["collate"],
            ws.task.message_ablation.train.batch, ws.device), tag=tag)
        row = {"dataset": split, "variant": name, "Dev_CV_AUPRC": st["locked_score"], "Dev_OOF_MCC_threshold": thr}
        row.update({f"{k}_fixed0.5": v for k, v in binary_metrics(y, p, 0.5).items()})
        row.update({f"{k}_OOFthr": v for k, v in binary_metrics(y, p, thr).items()})
        rows.append(row)
        save_residue_predictions(_root(ws) / f"predictions_{split}.csv.gz", df, ws.label, probability=p)
    ext = pd.DataFrame(rows)
    save_table(_root(ws) / "FINAL_MESSAGE_ABLATION_EXTERNAL.csv", ext)
    cmp_rows = [{"dataset": r.dataset, "method": f"Message ablation {name}", "AUPRC": r["AUPRC_fixed0.5"],
                 "AUROC": r["AUROC_fixed0.5"], "F1": r["F1_fixed0.5"], "MCC": r["MCC_fixed0.5"]}
                for _, r in ext.iterrows()]
    headline = (ws.state.get("external") or {}).get("headline")
    if headline is None:
        external_evaluation(ws)
        headline = ws.state["external"]["headline"]
    cmp_rows += [{"dataset": r.dataset, "method": f"Core {r.model}", "AUPRC": r["AUPRC_fixed0.5"],
                  "AUROC": r["AUROC_fixed0.5"], "F1": r["F1_fixed0.5"], "MCC": r["MCC_fixed0.5"]}
                 for _, r in headline.iterrows()]
    compare = pd.concat([pd.DataFrame(cmp_rows), baseline_compact_rows(load_baselines(ws.paths, ws.label))],
                        ignore_index=True).sort_values(["dataset", "AUPRC"], ascending=[True, False])
    save_table(_root(ws) / "FINAL_MESSAGE_ABLATION_COMPARISON.csv", compare)
    ws.state["message_ablation_external"] = {"table": ext, "compare": compare}
    return compare
