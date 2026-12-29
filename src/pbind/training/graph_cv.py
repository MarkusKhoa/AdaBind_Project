"""Native 5-fold cross-validation trainer for relation-aware residue graphs.

Development ablation for metal-ion binding (evaluated on DevSet1010 only; not used by
the locked AdaBind release predictor, which uses the coordination MLP in
``scripts/training_workflow.py``).
"""
from __future__ import annotations

import gc
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

from ..constants import SPLIT_OF_STORE
from ..data.structures import parse_protein_residues, resolve_predicted_pdb, validate_feature_alignment
from ..models.graph import EDGE_FEAT_DIM, PureResidueGraph, ResidualResidueGraph, build_relation_graph, filter_edges
from ..paths import Paths
from ..utils.torch_utils import clone_state, free_gpu
from . import gear_mlp as T


@dataclass(frozen=True)
class GraphConfig:
    hidden: int = 128
    edge_hidden: int = 32
    layers: int = 2
    epochs: int = 25
    patience: int = 5
    lr: float = 2e-4
    weight_decay: float = 1e-4
    proteins_per_batch_gpu: int = 8
    proteins_per_batch_cpu: int = 4
    alpha_init_raw: float = -2.2
    grad_clip: float = 2.0
    seed: int = 42
    cache_name: str = "metal_relation_graph"


RELATION_GRAPH_EXPERIMENTS = {
    "PureGraph_AA_Chem": {"blocks": ["AA", "CHEM"], "architecture": "pure", "edge_mode": "rich"},
    "PureGraph_AA_Atomic_Chem": {"blocks": ["AA", "ATOM", "CHEM"], "architecture": "pure", "edge_mode": "rich"},
    "ResidualGraph_AA_Atomic_Chem": {"blocks": ["AA", "ATOM", "CHEM"], "architecture": "residual", "edge_mode": "rich"},
    "ResidualGraph_Compact": {
        "blocks": ["AA", "ATOM", "CHEM", "METALSPEC", "ELEC3D", "TOPO", "SOLV", "SEQMOTIF"],
        "architecture": "residual", "edge_mode": "rich",
    },
    "ResidualGraph_DonorFocused": {"blocks": ["AA", "ATOM", "CHEM"], "architecture": "residual", "edge_mode": "donor"},
}

MAXIMAL_NO_ESM_BLOCKS = [
    "AA", "SEQCTX", "SPATIAL", "LOCAL", "ATOM", "CHEM",
    "ACCESS", "SHELL2", "ENV", "CONF",
    "METALSPEC", "ELEC3D", "TOPO", "SOLV", "SEQMOTIF",
]
MAXIMAL_NO_ESM_GRAPH_EXPERIMENT = {
    "MaximalNoESMGraph": {"blocks": MAXIMAL_NO_ESM_BLOCKS, "architecture": "pure", "edge_mode": "rich"},
}


def maximal_graph_config() -> GraphConfig:
    """Architecture used by the maximal no-ESM graph diagnostic."""
    return GraphConfig(hidden=160, edge_hidden=48, layers=3, epochs=25, patience=5, lr=2e-4, weight_decay=1e-4)


def graph_cache_path(base, split: str, cache_name: str = "metal_relation_graph") -> Path:
    root = base.base if isinstance(base, Paths) else Path(base)
    return root / "cache" / cache_name / f"{split}_graph18.pkl"


def ensure_graph_cache(store: dict, split: str, base, cache_name: str = "metal_relation_graph") -> dict:
    paths = base if isinstance(base, Paths) else Paths(Path(base), Path(base))
    fp = graph_cache_path(paths, split, cache_name)
    fp.parent.mkdir(parents=True, exist_ok=True)
    cache = pickle.loads(fp.read_bytes()) if fp.exists() else {}
    missing = [pid for pid in store if pid not in cache or cache[pid].get("n") != len(store[pid]["y"])]
    if not missing:
        return cache
    for pid in missing:
        item = store[pid]
        pdb = resolve_predicted_pdb(paths, pid, split)
        residues = parse_protein_residues(pdb, len(item["y"]))
        n, _ = validate_feature_alignment(pid, item["sequence"], residues)
        n = min(n, len(item["y"]))
        cache[pid] = build_relation_graph(residues[:n])
    with open(fp, "wb") as handle:
        pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return cache


def ensure_all_graph_caches(stores: dict, base, cache_name: str = "metal_relation_graph") -> dict:
    return {k: ensure_graph_cache(stores[k], SPLIT_OF_STORE[k], base, cache_name) for k in stores}


class GraphProteinDataset(Dataset):
    def __init__(self, store: dict, graph_cache: dict, ids, blocks, scaler: dict, edge_mode: str):
        self.store = store
        self.graph = graph_cache
        self.ids = list(ids)
        self.blocks = list(blocks)
        self.scaler = scaler
        self.edge_mode = edge_mode

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        pid = self.ids[i]
        item = self.store[pid]
        x = ((T.concat_features(item, self.blocks) - self.scaler["mean"]) / self.scaler["std"]).astype(np.float32)
        y = np.asarray(item["y"], dtype=np.int64)
        g = self.graph[pid]
        ei = np.asarray(g["edge_index"], dtype=np.int64)
        ea = np.asarray(g["edge_attr"], dtype=np.float32)
        ei, ea = filter_edges(ei, ea, self.edge_mode)
        return pid, torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(ei), torch.from_numpy(ea)


def graph_collate(batch):
    pids, xs, ys, eis, eas, lens = [], [], [], [], [], []
    offset = 0
    for pid, x, y, ei, ea in batch:
        pids.append(pid)
        xs.append(x)
        ys.append(y)
        lens.append(len(y))
        eis.append(ei + offset)
        eas.append(ea)
        offset += len(y)
    return (
        pids,
        torch.cat(xs).float(),
        torch.cat(ys).long(),
        torch.cat(eis, dim=1).long() if eis else torch.empty((2, 0), dtype=torch.long),
        torch.cat(eas).float() if eas else torch.empty((0, EDGE_FEAT_DIM), dtype=torch.float32),
        lens,
    )


@torch.inference_mode()
def predict_graph(model: nn.Module, store: dict, graph_cache: dict, ids, blocks, scaler: dict,
                  edge_mode: str, batch_size: int, device) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(GraphProteinDataset(store, graph_cache, ids, blocks, scaler, edge_mode),
                        batch_size=batch_size, shuffle=False, collate_fn=graph_collate)
    model.eval()
    ys, ps = [], []
    for _, x, y, ei, ea, _ in loader:
        logits = model(x.to(device), ei.to(device), ea.to(device))
        ys.append(y.numpy())
        ps.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps).astype(np.float32)


def train_graph_fold(store: dict, graph_cache: dict, train_ids, val_ids, blocks, architecture: str,
                     edge_mode: str, cfg: GraphConfig, device, seed: int):
    T.set_seed(seed)
    scaler = T.fit_streaming_standardizer(store, train_ids, blocks)
    in_dim = sum(np.asarray(store[train_ids[0]][b]).shape[1] for b in blocks)
    if architecture == "pure":
        model: nn.Module = PureResidueGraph(in_dim, cfg.hidden, cfg.edge_hidden, cfg.layers).to(device)
    elif architecture == "residual":
        model = ResidualResidueGraph(in_dim, cfg.hidden, cfg.edge_hidden, cfg.layers, cfg.alpha_init_raw).to(device)
    else:
        raise ValueError(f"Unsupported graph architecture: {architecture!r}")

    pos_weight = torch.tensor(T.class_pos_weight(store, train_ids), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    batch_size = cfg.proteins_per_batch_gpu if device.type == "cuda" else cfg.proteins_per_batch_cpu
    loader = DataLoader(GraphProteinDataset(store, graph_cache, train_ids, blocks, scaler, edge_mode),
                        batch_size=batch_size, shuffle=True, collate_fn=graph_collate)

    best_ap, best_state, best_epoch, bad = -np.inf, None, 0, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for _, x, y, ei, ea, _ in loader:
            opt.zero_grad(set_to_none=True)
            logits = model(x.to(device), ei.to(device), ea.to(device))
            loss = criterion(logits, y.float().to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        yv, pv = predict_graph(model, store, graph_cache, val_ids, blocks, scaler, edge_mode, batch_size, device)
        ap = float(average_precision_score(yv, pv))
        if ap > best_ap:
            best_ap, best_epoch, bad = ap, epoch, 0
            best_state = clone_state(model)
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if best_state is None:
        raise RuntimeError(f"Graph training failed to produce a valid checkpoint ({architecture}/{edge_mode})")
    model.load_state_dict(best_state)
    alpha = model.alpha if hasattr(model, "alpha") else float("nan")
    meta = {
        "best_val_auprc": best_ap,
        "best_epoch": best_epoch,
        "alpha": alpha,
        "n_params": T.count_params(model),
    }
    return model, scaler, meta


def _split_fold_ids(fold_idx: int, fold_ids, store: dict) -> tuple[list[str], list[str]]:
    val_set = set(fold_ids[fold_idx])
    train_ids = [pid for pid in store if pid not in val_set]
    val_ids = [pid for pid in fold_ids[fold_idx] if pid in store]
    return train_ids, val_ids


def run_graph_grid(stores: dict, fold_ids, base, experiments: dict,
                   run_version: str = "metal_relation_graph_ablation",
                   cfg: GraphConfig | None = None, device=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run or resume 5-fold relation-graph ablations and return (cv_df, external_df)."""
    cfg = cfg or GraphConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graphs = ensure_all_graph_caches(stores, base, cfg.cache_name)
    root_base = base.base if isinstance(base, Paths) else Path(base)
    root = root_base / "results" / run_version / "metal_binding"
    pred_dir = root / "fold_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    batch_size = cfg.proteins_per_batch_gpu if device.type == "cuda" else cfg.proteins_per_batch_cpu

    results: dict[str, list[dict]] = {}
    for name, exp in experiments.items():
        results[name] = []
        for fold in range(len(fold_ids)):
            pred_fp = pred_dir / f"{name}__fold{fold + 1}.pkl"
            if pred_fp.exists():
                results[name].append(pickle.loads(pred_fp.read_bytes()))
                continue
            train_ids, val_ids = _split_fold_ids(fold, fold_ids, stores["train"])
            t0 = time.time()
            model, scaler, meta = train_graph_fold(
                stores["train"], graphs["train"], train_ids, val_ids,
                exp["blocks"], exp["architecture"], exp["edge_mode"], cfg, device, cfg.seed + fold,
            )
            yv, pv = predict_graph(model, stores["train"], graphs["train"], val_ids,
                                   exp["blocks"], scaler, exp["edge_mode"], batch_size, device)
            y300, p300 = predict_graph(model, stores["test300"], graphs["test300"], list(stores["test300"]),
                                       exp["blocks"], scaler, exp["edge_mode"], batch_size, device)
            y46, p46 = predict_graph(model, stores["test46"], graphs["test46"], list(stores["test46"]),
                                     exp["blocks"], scaler, exp["edge_mode"], batch_size, device)
            record = {
                "name": name, "fold": fold + 1, "blocks": list(exp["blocks"]),
                "architecture": exp["architecture"], "edge_mode": exp["edge_mode"],
                "val_y": yv, "val_p": pv, "test300_y": y300, "test300_p": p300,
                "test46_y": y46, "test46_p": p46, "meta": meta, "seconds": time.time() - t0,
            }
            with open(pred_fp, "wb") as handle:
                pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)
            results[name].append(record)
            del model, scaler
            free_gpu(device)
            gc.collect()

    cv_rows, ext_rows = [], []
    for name, folds in results.items():
        aps = [T.binary_metrics(z["val_y"], z["val_p"], 0.5)["auprc"] for z in folds]
        oofy = np.concatenate([z["val_y"] for z in folds])
        oofp = np.concatenate([z["val_p"] for z in folds])
        threshold = T.choose_f1_threshold(oofy, oofp)
        alphas = [z["meta"].get("alpha", float("nan")) for z in folds]
        finite_alphas = [a for a in alphas if np.isfinite(a)]
        cv_rows.append({
            "representation": name,
            "CV_AUPRC": float(np.mean(aps)),
            "CV_AUPRC_SD": float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0,
            "fold_AUPRC": json.dumps(aps),
            "OOF_threshold": threshold,
            "mean_alpha": float(np.mean(finite_alphas)) if finite_alphas else float("nan"),
        })
        for split_name, y_key, p_key in (("TestSet300", "test300_y", "test300_p"),
                                         ("TestSetNew46", "test46_y", "test46_p")):
            y = folds[0][y_key]
            p = np.mean(np.stack([z[p_key] for z in folds]), axis=0)
            m05 = T.binary_metrics(y, p, 0.5)
            mth = T.binary_metrics(y, p, threshold)
            ext_rows.append({
                "representation": name, "dataset": split_name,
                "AUPRC": m05["auprc"], "AUROC": m05["auroc"],
                "F1@0.5": m05["f1"], "MCC@0.5": m05["mcc"],
                "OOF_threshold": threshold, "F1@OOF": mth["f1"], "MCC@OOF": mth["mcc"],
            })

    cv_df = pd.DataFrame(cv_rows).sort_values("CV_AUPRC", ascending=False).reset_index(drop=True)
    ext_df = pd.DataFrame(ext_rows)
    cv_df.to_csv(root / "cv_summary.csv", index=False)
    ext_df.to_csv(root / "external_summary.csv", index=False)
    return cv_df, ext_df
