"""Metal-ion development ablation pipelines (structural embeddings, fusion, residue graph, site hypergraph).

Development ablation for metal-ion binding (evaluated on DevSet1010 only; not used by
the locked AdaBind release predictor, which uses the coordination MLP in
``scripts/training_workflow.py``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import DEV, STORE_KEY
from ..evaluation.selection import lock_if_gain, rank_vs_reference
from ..groups.bank import load_bank, summarize_audit
from ..models.fusion import ConcatMLP, GatedFusion, LatentExpertMoE, ModalityAttention, ProjectedConcat
from ..models.hypergraph import MetalSiteHypergraph
from ..tasks import metal as M
from ..training.datasets import GroupProteinDataset, make_group_collate
from ..training.group_cv import run_group_cv
from ..training.local_cv import run_local_cv
from ..training.loop import TrainConfig
from ..training.modalities import build_packs, modality_dims, modality_spec
from ..utils.cache import save_json, save_table
from .features import ensure_structures
from .workspace import Workspace


def _ablation_dir(ws: Workspace, *parts: str) -> Path:
    return ws.results_dir(M.ABLATION_RUN_ROOT, *parts)


def _available_blocks(ws: Workspace) -> set[str]:
    ws.require_backend()
    sample = next(iter(ws.ctx.stores[STORE_KEY[DEV]].values()))
    return {k for k, v in sample.items() if isinstance(v, np.ndarray) and v.ndim == 2}


def _resolved_blocks(ws: Workspace, blocks=None) -> tuple[str, list[str]]:
    if blocks is not None:
        return "custom", list(blocks)
    if "metal_ablation_representation" in ws.state:
        dec = ws.state["metal_ablation_representation"]
        return dec["best_representation"], list(dec["best_blocks"])
    avail = _available_blocks(ws)
    chosen = [*M.COORDINATION_ANCHOR_BLOCKS, *(["ESMIF"] if "ESMIF" in avail else [])]
    name = "ESM+Coordination+ESMIF" if "ESMIF" in avail else "ESM+Coordination"
    return name, chosen


def metal_fusion_registry() -> dict:
    """Multimodal per-residue fusion architectures evaluated on DevSet1010 for metal ions."""
    return {
        "ConcatMLP": lambda dims: ConcatMLP(dims),
        "ProjectedConcat": lambda dims: ProjectedConcat(dims),
        "GatedFusion": lambda dims: GatedFusion(dims),
        "ModalityAttention": lambda dims: ModalityAttention(dims),
        "LatentMetalMoE": lambda dims: LatentExpertMoE(dims),
    }


def structural_representation_screen(ws: Workspace) -> dict:
    """Dev-only 5-fold MLP screen comparing ESM-IF1 and METAL_SITE_CTX additions to coordination blocks."""
    avail = _available_blocks(ws)
    grid = {name: list(blocks) for name, blocks in M.STRUCTURAL_ABLATION_GRID.items() if set(blocks) <= avail}
    if not grid:
        raise ValueError(f"None of STRUCTURAL_ABLATION_GRID entries are available in store (have {sorted(avail)})")
    cv, folds = ws.gear.suite.run_dev_cv_only(
        ws.ctx, grid, models=("MLP",), run_version=M.ABLATION_RUN_VERSIONS["structural_screen"],
    )
    ref = "ESM+Coordination" if "ESM+Coordination" in set(cv.representation) else str(cv.iloc[0].representation)
    ranked = rank_vs_reference(cv, ref, dims=M.dims_of(grid))
    out_dir = _ablation_dir(ws)
    save_table(out_dir / "structural_representation_cv.csv", ranked)
    save_table(out_dir / "structural_representation_folds.csv", folds)
    best = str(ranked.iloc[0].representation)
    decision = {
        "reference_representation": ref,
        "best_representation": best,
        "best_blocks": list(grid[best]),
        "best_dev_cv_auprc": float(ranked.iloc[0].CV_AUPRC),
        "evaluated_representations": list(grid),
    }
    save_json(out_dir / "structural_representation_decision.json", decision)
    ws.state["metal_ablation_representation"] = decision
    return {"summary": ranked, "folds": folds, "decision": decision}


def multimodal_fusion_screen(ws: Workspace, blocks=None, archs=None, force: bool = False,
                             train_cfg: TrainConfig | None = None) -> dict:
    """Dev-only 5-fold screen of multimodal fusion architectures on locked metal blocks."""
    rep_name, selected = _resolved_blocks(ws, blocks)
    spec = modality_spec(selected, M.METAL_MODALITY_GROUPS)
    dims = modality_dims(ws.ctx, DEV, spec, str(ws.dev.iloc[0].prot_id))
    dev_pack = build_packs(ws.ctx, {DEV: ws.dev}, spec, M.LABEL)[DEV]
    registry = metal_fusion_registry()
    selected_archs = list(archs or registry)
    cfg = train_cfg or M.METAL_FUSION_TRAIN
    state_root = _ablation_dir(ws, "fusion_states")

    results = {}
    for arch in selected_archs:
        results[arch] = run_local_cv(
            arch, registry[arch], dims, dev_pack, ws.folds, state_root,
            rep_name, selected, cfg, ws.device, force=force,
        )
    summary = (pd.DataFrame([r.summary for r in results.values()])
               .sort_values("CV_AUPRC_mean", ascending=False).reset_index(drop=True))
    out_dir = _ablation_dir(ws)
    save_table(out_dir / "multimodal_fusion_cv.csv", summary)
    save_table(out_dir / "multimodal_fusion_folds.csv", pd.concat([r.folds for r in results.values()]))
    best = str(summary.iloc[0].architecture)
    concat_score = results["ConcatMLP"].score if "ConcatMLP" in results else results[best].score
    locked = lock_if_gain(best, results[best].score, "ConcatMLP", concat_score) if "ConcatMLP" in results else best
    decision = {
        "representation": rep_name,
        "blocks": selected,
        "locked_architecture": locked,
        "locked_dev_cv_auprc": results[locked].score,
        "best_raw_architecture": best,
        "best_raw_dev_cv_auprc": results[best].score,
    }
    save_json(out_dir / "multimodal_fusion_decision.json", decision)
    ws.state["metal_ablation_fusion"] = {"summary": summary, "results": results, "decision": decision}
    return ws.state["metal_ablation_fusion"]


def site_hypergraph_screen(ws: Workspace, blocks=None, names=None, force: bool = False,
                           train_cfg: TrainConfig | None = None) -> dict:
    """Dev-only 5-fold CV for MetalSiteHypergraph variants on the metal_coordination_sites bank."""
    rep_name, selected = _resolved_blocks(ws, blocks)
    spec = modality_spec(selected, M.METAL_MODALITY_GROUPS)
    dims = modality_dims(ws.ctx, DEV, spec, str(ws.dev.iloc[0].prot_id))
    ensure_structures(ws)
    bank, audit = load_bank(ws.paths, ws.splits, "metal_coordination_sites", force=force)
    out_dir = _ablation_dir(ws)
    save_table(out_dir / "metal_coordination_sites_audit.csv", audit)
    print(summarize_audit(audit).to_string(index=False))

    collate = make_group_collate(bank.feat_dim)
    cfg = train_cfg or M.METAL_SITE_HG_TRAIN
    selected_names = list(names or M.METAL_SITE_HYPERGRAPHS)
    results = {}
    for name in selected_names:
        hg_cfg = M.METAL_SITE_HYPERGRAPHS[name]
        results[name] = run_group_cv(
            name,
            lambda c=hg_cfg: MetalSiteHypergraph(dims, static_dim=bank.feat_dim, **c),
            lambda df: GroupProteinDataset(ws.ctx, DEV, df, spec, bank, M.LABEL),
            collate, ws.dev, ws.folds, M.LABEL,
            _ablation_dir(ws, "site_hypergraph_states", name),
            {"representation": rep_name, "blocks": selected},
            cfg, device=ws.device, force=force,
        )

    summary = (pd.DataFrame([r.summary for r in results.values()])
               .sort_values("CV_AUPRC_mean", ascending=False).reset_index(drop=True))
    save_table(out_dir / "site_hypergraph_cv.csv", summary)
    save_table(out_dir / "site_hypergraph_folds.csv", pd.concat([r.folds for r in results.values()]))
    best = str(summary.iloc[0].architecture)
    alphas = [float(1.0 / (1.0 + np.exp(-float(s["alpha_logit"]))))
              for _, s in sorted(results[best].states.items()) if "alpha_logit" in s]
    decision = {
        "representation": rep_name,
        "blocks": selected,
        "best_hypergraph": best,
        "best_dev_cv_auprc": results[best].score,
        "alpha_by_fold": alphas,
        "alpha_mean": float(np.mean(alphas)) if alphas else None,
    }
    save_json(out_dir / "site_hypergraph_decision.json", decision)
    ws.state["metal_ablation_hypergraph"] = {"summary": summary, "results": results, "decision": decision, "bank": bank}
    return ws.state["metal_ablation_hypergraph"]


def residue_graph_screen(ws: Workspace, blocks=None, cfg=None) -> dict:
    """Dev-only 5-fold CV for ResidualResidueGraph (rich and donor edges) on locked metal blocks."""
    if ws.gear.graph is None:
        raise RuntimeError("residue_graph_screen requires a backend with graph support")
    rep_name, selected = _resolved_blocks(ws, blocks)
    experiments = {
        "ResidualGraph_Locked_Rich": {"blocks": selected, "architecture": "residual", "edge_mode": "rich"},
        "ResidualGraph_Locked_Donor": {"blocks": selected, "architecture": "residual", "edge_mode": "donor"},
    }
    g = ws.gear.graph
    cv, ext = g.run_graph_grid(
        ws.ctx.stores, ws.ctx.fold_ids, ws.paths.base, experiments,
        run_version=M.ABLATION_RUN_VERSIONS["residue_graph"],
        cfg=cfg or g.GraphConfig(), device=ws.device,
    )
    out_dir = _ablation_dir(ws)
    save_table(out_dir / "residue_graph_cv.csv", cv)
    save_table(out_dir / "residue_graph_external_exploratory.csv", ext)
    decision = {
        "representation": rep_name,
        "blocks": selected,
        "best_graph": str(cv.iloc[0].representation),
        "best_dev_cv_auprc": float(cv.iloc[0].CV_AUPRC),
    }
    save_json(out_dir / "residue_graph_decision.json", decision)
    ws.state["metal_ablation_graph"] = {"cv": cv, "external": ext, "decision": decision}
    return ws.state["metal_ablation_graph"]
