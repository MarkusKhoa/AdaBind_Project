#!/usr/bin/env python
"""Prepare training inputs, fit AdaBind models, and evaluate benchmark predictions."""
from __future__ import annotations

import argparse
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from pbind.backend.native import get_fold_train_val_ids
from pbind.constants import DEV, STORE_KEY
from pbind.data.folds import fold_frames, official_order
from pbind.models.hypergraph import GroupHypergraph
from pbind.models.registry import get_model
from pbind.training.datasets import GroupProteinDataset, make_group_collate
from pbind.training.gear_mlp import GearConfig, predict_neural, train_neural
from pbind.training.group_cv import LossConfig, predict_groups, train_group_fold
from pbind.training.loop import TrainConfig
from pbind.utils.cache import save_json, save_npz
from sklearn.metrics import average_precision_score

from benchmark_metrics import score
from prepare_release import sha256
from evaluate_benchmark import load_inputs, load_profile, pooled_development_mcc_threshold, prediction_models
from training_inputs import (
    LABELS, SPLITS, TASKS, bank_spec, input_paths, modalities, output_dir, prepare_features, read_bank,
    required_blocks, validate_features,
)

SEEDS = {"metal": (42,), "small": (2026,), "nuclear": (2026,), "dna": (2026, 3026, 4026), "rna": (2026, 3026, 4026)}
TESTS = SPLITS[1:]


def probability_ok(values, size):
    return values.shape == (size,) and np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()


def hypergraph_fold(task, frames, fold_pair, stores, bank, fold, seed, device, restored=None, epochs=32):
    spec = modalities(task)
    dims = {key: sum(stores["train"][frames[DEV].prot_id.iloc[0]][b].shape[1] for b in blocks)
            for key, blocks in spec.items()}

    def make_model():
        return GroupHypergraph(dims, group=bank.group, static_dim=bank.feat_dim, mode="attention")

    def dataset(split, df):
        return GroupProteinDataset(SimpleNamespace(stores=stores), split, df, spec, bank, LABELS[task],
                                   mask="na_kind_known" if task in ("dna", "rna") else None)

    cfg = TrainConfig(batch=4, epochs=epochs, patience=6, seed=seed, seed_offset=100)
    collate = make_group_collate(bank.feat_dim)
    tr, va = fold_pair
    if restored is None:
        model, state = train_group_fold(make_model, dataset(DEV, tr), dataset(DEV, va), collate, fold, cfg,
                                        LossConfig(), device, task)
    else:
        model = make_model().to(device)
        model.load_state_dict(restored)
        state = restored

    def predict(split, df):
        return predict_groups(model, dataset(split, df), collate, cfg.batch, device)[0]

    return state, predict


def metal_fold(stores, fold_ids, fold, seed, device, restored=None, epochs=30):
    blocks = required_blocks("metal")
    cfg = GearConfig(seed=seed, neural_epochs=epochs)
    train, val = get_fold_train_val_ids(fold - 1, fold_ids, stores["train"])
    fold_seed = seed + fold - 1 + 1000 * get_model("MLP").seed_offset
    if restored is None:
        model, scaler, meta = train_neural("MLP", stores["train"], train, val, blocks, cfg, fold_seed, device)
        state = {"state_dict": model.state_dict(), "blocks": list(blocks), "meta": meta,
                 "scaler": {k: torch.from_numpy(v) for k, v in scaler.items()}}
    else:
        if restored["blocks"] != list(blocks):
            raise ValueError("Checkpoint uses different metal-ion feature blocks")
        state = restored
        scaler = {k: v.numpy() for k, v in state["scaler"].items()}
        model = get_model("MLP").build(len(scaler["mean"]), cfg, fold_seed).to(device)
        model.load_state_dict(state["state_dict"])

    def predict(split, df):
        return predict_neural(model, "MLP", stores[STORE_KEY[split]], df.prot_id, blocks, scaler, device,
                              cfg.proteins_per_batch_mlp)[1]

    return state, predict


def write_fold(folder, state, predictions, meta):
    """Publish a completed local fold as one directory."""
    from tempfile import TemporaryDirectory

    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".fold-") as temporary:
        temp = Path(temporary)
        torch.save(state, temp / "checkpoint.pt")
        save_npz(temp / "predictions.npz", **predictions)
        save_json(temp / "run.json", {**meta, "output_sha256": {
            name: sha256(temp / name) for name in ("checkpoint.pt", "predictions.npz")
        }})
        temp.rename(folder)


def read_fold(folder, expected):
    import json

    meta = json.loads((folder / "run.json").read_text())
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{folder}: fold metadata differs from the requested run")
    for name in ("checkpoint.pt", "predictions.npz"):
        if sha256(folder / name) != meta["output_sha256"][name]:
            raise ValueError(f"{folder}/{name}: fold checksum mismatch")
    return meta


def selected_tasks(task):
    return TASKS if task == "all" else (task,)


def run_training(args, paths, profile):
    work, run = args.work.resolve(), args.run.absolute()
    tasks = selected_tasks(args.task)
    if (run.resolve() != run or run.resolve().is_relative_to(paths.base)
            or run.resolve().is_relative_to(work) or work.is_relative_to(run.resolve())):
        raise ValueError("--run must be a separate local directory outside the inputs")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.import_checkpoints and (len(tasks) != 1 or args.fold is None or args.seed is None):
        raise ValueError("Checkpoint replay requires exactly one task, fold, and seed")
    for task in tasks:
        frames, folds, store, fingerprint = validate_features(paths, work, profile, (task,))
        if task != "metal":
            frames[DEV] = frames[DEV].set_index("prot_id", drop=False).loc[official_order(folds)].reset_index(drop=True)
        blocks = required_blocks(task)
        stores = {STORE_KEY[s]: store.protein_store(s, LABELS[task] if task not in ("dna", "rna") else "nuclear_binding",
                                                   blocks, order=frames[s].prot_id)
                  for s in SPLITS}
        bank = read_bank(work, bank_spec(task), frames) if bank_spec(task) else None
        seeds = (args.seed,) if args.seed is not None else SEEDS[task]
        if not set(seeds) <= set(SEEDS[task]):
            raise ValueError(f"{task}: expected benchmark seed from {SEEDS[task]}")
        epochs = args.epochs or (30 if task == "metal" else 32)
        for seed in seeds:
            for fold in (args.fold,) if args.fold else sorted(folds):
                folder = output_dir(run, run / task / f"seed{seed}" / f"fold{fold}")
                source = args.import_checkpoints
                if args.checkpoint_source:
                    source = args.checkpoint_source / task / f"seed{seed}" / f"fold{fold}.pt"
                expected = {"task": task, "seed": seed, "fold": fold, "inputs_sha256": fingerprint,
                            "epochs": epochs, "checkpoint_source": "archive" if source else "training"}
                if source:
                    expected["source_sha256"] = sha256(source)
                if folder.exists():
                    read_fold(folder, expected)
                    print(f"{task}/{seed}/{fold}: reusing checked local outputs", flush=True)
                    continue
                tr, va = fold_frames(frames[DEV], folds, fold)
                restored = torch.load(source, map_location="cpu", weights_only=True) if source else None
                if task == "metal":
                    state, predict = metal_fold(stores, list(folds.values()), fold, seed, device, restored, epochs)
                else:
                    state, predict = hypergraph_fold(task, frames, (tr, va), stores, bank, fold, seed, device,
                                                     restored, epochs)
                pp = {s: predict(s, df) for s, df in ((DEV, va), *((s, frames[s]) for s in TESTS))}
                for s, df in ((DEV, va), *((s, frames[s]) for s in TESTS)):
                    if not probability_ok(pp[s], int(df.sequence.str.len().sum())):
                        raise ValueError(f"{task}/{s}: invalid scores")
                    pp[f"ids_{s}"] = df.prot_id.to_numpy(dtype=str)
                y = np.concatenate(va[LABELS[task]].to_list())
                meta = {**expected, "val_auprc": float(average_precision_score(y, pp[DEV])),
                        "python": platform.python_version(), "torch": str(torch.__version__),
                        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)}
                write_fold(folder, state, pp, meta)
                print(f"{task}/{seed}/{fold}: validation AUPRC {meta['val_auprc']:.6f}", flush=True)


def align_scores(df, ids, probabilities):
    """Align a concatenated prediction by its saved protein order and official residue lengths."""
    lengths = df.groupby("prot_id", sort=False).size()
    expected = lengths.index.to_numpy(dtype=str)
    if (len(ids) != len(expected) or set(ids) != set(expected)
            or not probability_ok(probabilities, len(df))):
        raise ValueError("Prediction does not cover the expected proteins and residues")
    if np.array_equal(ids, expected):
        return probabilities
    ends = np.cumsum(lengths.loc[ids].to_numpy())
    blocks = dict(zip(ids, np.split(probabilities, ends[:-1])))
    return np.concatenate([blocks[pid] for pid in expected])


def assemble(run, task, inputs, folds, fingerprint):
    dev = inputs[DEV]
    draws = {s: [] for s in SPLITS}
    for seed in SEEDS[task]:
        oof = np.full(len(dev), np.nan)
        external = {s: [] for s in TESTS}
        for fold in sorted(folds):
            folder = run / task / f"seed{seed}" / f"fold{fold}"
            meta = read_fold(folder, {"task": task, "seed": seed, "fold": fold, "inputs_sha256": fingerprint})
            if meta["epochs"] != (30 if task == "metal" else 32):
                raise ValueError(f"{folder}: benchmark evaluation requires a complete training run")
            with np.load(folder / "predictions.npz", allow_pickle=False) as z:
                for split in SPLITS:
                    df = dev.loc[dev.fold.eq(fold)] if split == DEV else inputs[split]
                    p = align_scores(df, z[f"ids_{split}"], z[split])
                    if split == DEV:
                        oof[dev.fold.eq(fold)] = p
                    else:
                        external[split].append(p.astype(np.float64))
        if np.isnan(oof).any():
            raise ValueError(f"{task}/{seed}: incomplete development OOF scores")
        draws[DEV].append(oof)
        for split in TESTS:
            draws[split].append(np.mean(external[split], axis=0))
    return {s: np.mean(predictions, axis=0) for s, predictions in draws.items()}


def evaluate_training(args, paths, profile):
    inputs = load_inputs(args.benchmark, profile)
    rows = []
    for task in selected_tasks(args.task):
        _, folds, _, fingerprint = validate_features(paths, args.work, profile, (task,))
        p = assemble(args.run, task, inputs, folds, fingerprint)
        config = profile["profiles"][task]
        label = config["label"]
        dev = inputs[DEV]
        keep = dev.na_kind_known.to_numpy() if task in ("dna", "rna") else np.ones(len(dev), dtype=bool)
        threshold = pooled_development_mcc_threshold(dev[label].to_numpy()[keep], p[DEV][keep])
        for split in TESTS:
            df = inputs[split]
            idx = df.na_kind_known.to_numpy() if task in ("dna", "rna") else np.ones(len(df), dtype=bool)
            y = df[label].to_numpy()[idx]
            models = prediction_models(df.loc[idx], task, config)
            ref, ref_threshold = models["AdaBind"]
            results = score(y, pd.factorize(df.prot_id[idx])[0],
                            {"run": (p[split][idx], threshold), "reference": (ref, ref_threshold)},
                            args.boot, profile["bootstrap"]["seed"])
            rows.extend({"task": task, "split": split, **r} for r in results)
        print(f"{task}: run MCC threshold {threshold:.9f}; reference {config['threshold']:.9f}")
    out = output_dir(args.run, args.run.absolute() / "training_metrics.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True, help="raw release or its containing directory")
    cli.add_argument("--work", type=Path, required=True, help="separate local directory for training inputs")
    sub = cli.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--task", choices=(*TASKS, "all"), default="all")
    prepare.add_argument("--structures", type=Path, help="exact-sequence chain-A archive root")
    prepare.add_argument("--esm-batch-size", type=int, default=2)
    train = sub.add_parser("train")
    train.add_argument("--task", choices=(*TASKS, "all"), default="all")
    train.add_argument("--run", required=True, type=Path, help="separate local directory for training outputs")
    train.add_argument("--seed", type=int)
    train.add_argument("--fold", type=int, choices=range(1, 6))
    train.add_argument("--device")
    train.add_argument("--epochs", type=int, help="shorten a run for smoke testing")
    replay = train.add_mutually_exclusive_group()
    replay.add_argument("--import-checkpoints", type=Path, help="replay one existing tensor checkpoint read-only")
    replay.add_argument("--checkpoint-source", type=Path, help="read-only tree with <task>/seed<seed>/fold<fold>.pt")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--task", choices=(*TASKS, "all"), default="all")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--benchmark", type=Path, required=True)
    evaluate.add_argument("--boot", type=int, default=10000)
    args = cli.parse_args()
    try:
        profile = load_profile()
        paths = input_paths(args.base, args.work)
        args.work = args.work.absolute()
        if args.command == "prepare":
            if args.esm_batch_size < 1:
                raise ValueError("--esm-batch-size must be positive")
            prepare_features(paths, args.work, profile, selected_tasks(args.task), args.structures, args.esm_batch_size)
            validate_features(paths, args.work, profile, selected_tasks(args.task))
            print("Training inputs verified")
        elif args.command == "train":
            if args.epochs is not None and args.epochs < 1:
                raise ValueError("--epochs must be positive")
            run_training(args, paths, profile)
        else:
            if args.boot < 2:
                raise ValueError("--boot must be at least 2")
            evaluate_training(args, paths, profile)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        cli.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
