"""Assemble and validate the inputs used by the benchmark training profiles."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pbind.constants import DEV
from pbind.data.folds import find_fold_dir, load_official_folds, official_order
from pbind.data.loading import backend_frames
from pbind.data.structures import ARCHIVE_NAME, ensure_normalized_pdbs
from pbind.features.store import FEATURE_GROUPS, FeatureStore, build_feature_store
from pbind.groups.bank import GROUP_BANKS, GroupBank, load_bank
from pbind.paths import Paths
from pbind.utils.cache import save_json

from prepare_release import sha256

SPLITS = (DEV, "TestSet300", "TestSetNew46")
METAL_BLOCKS = ("ESM", "ATOM", "CHEM", "METALSPEC", "ELEC3D", "TOPO", "SOLV", "SEQMOTIF", "ESMIF")
SMALL_MODALITIES = {"ESM": ("ESM",), "POCKET": ("ACCESS", "SM_POCKET3D44", "SM_TOPO16"), "ESMIF_EF": ("ESMIF_EF",)}
PATCH_MODALITIES = {"ESM": ("ESM",), "ELECTRO": ("ACCESS",), "PATCH": ("NA_PATCH3D40", "NA_TOPO12"),
                    "ESMIF_EF": ("ESMIF_EF",)}
TASKS = ("metal", "small", "dna", "rna", "nuclear")
GROUPS = {
    "metal": ("ESM", "ATOM_CHEM", "MULTI2", "ESMIF"),
    "small": ("ESM", "MECH1", "SM_V1", "ESMIF_EF"),
    "nuclear": ("ESM", "MECH1", "NA_V1", "ESMIF_EF"),
}
LABELS = {"metal": "metal_binding", "small": "small_binding", "nuclear": "nuclear_binding",
          "dna": "dna_binding", "rna": "rna_binding"}
INPUTS = "training_inputs.json"


def input_paths(base: Path, work: Path) -> Paths:
    raw = base if (base / "labels").is_dir() else base / "benchmark_data"
    return Paths(raw.resolve(), work.resolve())


def output_dir(path: Path, target: Path) -> Path:
    """Validate a generated-output path before creating any files."""
    path, target = path.resolve(), target.absolute()
    resolved = target.resolve()
    if (not resolved.is_relative_to(path) or target != resolved
            or any(part in {"checkpoints", "final_model", "trained_models", ".git"} for part in resolved.parts)
            or resolved.is_relative_to(Path("/content/drive"))):
        raise ValueError(f"Use a separate local output directory: {target}")
    return resolved


def task_groups(task):
    return GROUPS[task if task in ("metal", "small") else "nuclear"]


def required_blocks(task):
    if task == "metal":
        return METAL_BLOCKS
    return tuple(b for blocks in modalities(task).values() for b in blocks)


def modalities(task):
    return SMALL_MODALITIES if task == "small" else PATCH_MODALITIES


def bank_spec(task):
    if task == "metal":
        return None
    return GROUP_BANKS["small_pocket_v1" if task == "small" else "nuclear_patch_v1"]


def release_frames(paths: Paths, profile: dict):
    for name, digest in profile["inputs"].items():
        if name.startswith(("labels/", "folds/")) and sha256(paths.base / name) != digest:
            raise ValueError(f"{name}: input differs from the benchmark")
    folds = load_official_folds(find_fold_dir(paths, clone=False))
    ids = official_order(folds)
    frames = dict(zip(SPLITS, backend_frames(paths, ids).values()))
    if set(ids) != set(frames[DEV].prot_id):
        raise ValueError("Development features must cover every official fold protein")
    kinds = pd.read_csv(paths.base / "labels/dna_rna_kinds.csv", dtype=str).set_index("prot_id").kind
    for df in frames.values():
        kind = df.prot_id.map(kinds).fillna("U")
        nuclear = df.nuclear_binding
        df["rna_binding"] = [y if k in ("R", "B") else [0] * len(y) for y, k in zip(nuclear, kind)]
        df["dna_binding"] = [y if k in ("D", "B") else [0] * len(y) for y, k in zip(nuclear, kind)]
        df["na_kind_known"] = ~nuclear.map(any) | kind.isin(("D", "R", "B"))
    return frames, folds


def bank_path(root, spec, split, pid):
    return root.joinpath("cache", *spec.cache_parts, split, f"{pid}.npz")


def training_paths(paths: Paths, work: Path) -> Paths:
    """Read release CSVs and raw PDBs while placing generated files under the workspace."""
    class TrainingPaths(Paths):
        @property
        def feature_store(self):
            return self.local / "feature_store"

        @property
        def cache(self):
            return self.local / "cache"

    return TrainingPaths(paths.base, work)


def prepare_features(paths, work, profile, tasks, structures=None, batch_size=2):
    frames, _ = release_frames(paths, profile)
    work = output_dir(work, work)
    paths = training_paths(paths, work)
    if paths.base.is_relative_to(work) or work.is_relative_to(paths.base):
        raise ValueError("Use a workspace outside the raw release directory")
    if structures is not None:
        import shutil

        for split, df in frames.items():
            folder = output_dir(work, work / ARCHIVE_NAME / split)
            folder.mkdir(parents=True, exist_ok=True)
            for pid in df.prot_id:
                dst = folder / f"{pid}.pdb"
                src = structures / split / f"{pid}.pdb"
                if not src.is_file():
                    raise FileNotFoundError(src)
                if dst.exists():
                    if sha256(dst) != sha256(src):
                        raise ValueError(f"{dst}: PDB differs from the selected exact-chain source")
                else:
                    shutil.copyfile(src, dst)
    groups = list(dict.fromkeys(g for task in tasks for g in task_groups(task)))
    build_feature_store(paths, frames, groups, esm_batch_size=batch_size)
    if any(bank_spec(task) for task in tasks):
        ensure_normalized_pdbs(paths, frames, None, repack="never")
        for name in {bank_spec(t).name for t in tasks if bank_spec(t)}:
            load_bank(paths, frames, name)
    write_manifest(work, frames, tasks)


def input_files(work, frames, tasks):
    store = FeatureStore(work / "feature_store")
    files = {store.root / "manifest.json"}
    for split, df in frames.items():
        root = store.split_dir(split)
        files.update((root / "index.csv", root / "labels.npz"))
        for task in tasks:
            files.update(root / f"{block}.npy" for block in required_blocks(task))
            spec = bank_spec(task)
            if spec:
                files.update(bank_path(work, spec, split, pid) for pid in df.prot_id)
    return files


def write_manifest(work, frames, tasks):
    files = input_files(work, frames, tasks)
    save_json(work / INPUTS, {"version": 1, "tasks": list(tasks), "files": {
        path.relative_to(work).as_posix(): sha256(path) for path in sorted(files)
    }})


def validate_bank(path, spec, length):
    names = ("edge_res", f"edge_{spec.group}", f"{spec.group}_feat")
    with np.load(path, allow_pickle=False) as z:
        er, eg, feat = (z[n] for n in names)
    cap = 128 if spec.group == "patch" else 160
    if (er.ndim != 1 or eg.shape != er.shape or er.dtype.kind not in "iu" or eg.dtype.kind not in "iu"
            or feat.ndim != 2 or feat.shape[1] != spec.feat_dim or len(feat) > cap
            or not np.isfinite(feat).all()
            or np.any((er < 0) | (er >= length)) or np.any((eg < 0) | (eg >= len(feat)))):
        raise ValueError(f"{path}: invalid residue or candidate rows")
    return er.astype(np.int64), eg.astype(np.int64), feat.astype(np.float32)


def read_bank(work, spec, frames):
    bank = GroupBank(spec)
    for split, df in frames.items():
        for row in df.itertuples():
            bank[split, row.prot_id] = validate_bank(bank_path(work, spec, split, row.prot_id), spec, len(row.sequence))
    return bank


def validate_features(paths, work, profile, tasks):
    frames, folds = release_frames(paths, profile)
    manifest_path = work / INPUTS
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or not set(tasks) <= set(manifest["tasks"]):
        raise ValueError("Training input manifest lacks requested profiles")
    for file in sorted(input_files(work, frames, tasks)):
        key = file.relative_to(work).as_posix()
        if sha256(file) != manifest["files"].get(key):
            raise ValueError(f"{key}: training input checksum mismatch")
    store = FeatureStore(work / "feature_store")
    blocks = {b: g for g in FEATURE_GROUPS.values() for b in g.blocks}
    for split, df in frames.items():
        idx = store.index(split)
        if not idx.prot_id.is_unique or set(idx.prot_id) != set(df.prot_id):
            raise ValueError(f"{split}: feature index has a different protein set")
        ordered = df.set_index("prot_id").loc[idx.prot_id]
        lengths = ordered.sequence.str.len().to_numpy()
        ends = np.cumsum(lengths)
        if (not np.array_equal(idx.sequence, ordered.sequence)
                or not np.array_equal(idx.end, ends) or not np.array_equal(idx.start, ends - lengths)):
            raise ValueError(f"{split}: feature index residue order differs")
        for field in ("metal_binding", "small_binding", "nuclear_binding"):
            if not np.array_equal(store.labels(split, field), np.concatenate(ordered[field].tolist())):
                raise ValueError(f"{split}/{field}: feature labels differ from the release")
        for block in {b for task in tasks for b in required_blocks(task)}:
            arr, group = store.block(split, block), blocks[block]
            if (arr.shape != (ends[-1], group.dim(block)) or arr.dtype != group.dtype(block)
                    or not np.isfinite(arr).all()):
                raise ValueError(f"{split}/{block}: invalid feature data")
    for spec in {bank_spec(t).name for t in tasks if bank_spec(t)}:
        read_bank(work, GROUP_BANKS[spec], frames)
    covered = input_files(work, frames, tasks)
    profile_hash = hashlib.sha256(
        json.dumps({p.relative_to(work).as_posix(): manifest["files"][p.relative_to(work).as_posix()]
                    for p in covered}, sort_keys=True).encode()
    ).hexdigest()
    return frames, folds, store, profile_hash
