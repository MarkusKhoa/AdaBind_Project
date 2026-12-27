"""Regression tests for release extraction and strict validation."""
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pandas as pd
import pytest

from scripts.prepare_release import prepare, sha256

ROOT = Path(__file__).resolve().parents[1]


def archive(tmp_path, name, root):
    path = tmp_path / f"{name}.zip"
    with ZipFile(path, "w") as zip_file:
        zip_file.writestr(f"{root}/fold1.pt", name)
    return {"filename": path.name, "sha256": sha256(path), "root": root}


@pytest.mark.parametrize("flags", [{}, {"force": True}, {"check_only": True}])
def test_duplicate_archive_root_keeps_existing_bundle(tmp_path, flags):
    path = tmp_path / "release" / "final_model" / "dna"
    path.mkdir(parents=True)
    existing = path / "fold1.pt"
    existing.write_text("existing model")
    manifest = {"tiers": {"inference": ["first", "second"]},
                "artifacts": {name: archive(tmp_path, name, "final_model") for name in ("first", "second")}}
    with pytest.raises(ValueError, match="belongs to both"):
        prepare(manifest, "inference", tmp_path, path.parents[1], **flags)
    assert existing.read_text() == "existing model"
    assert sorted(path.parent.iterdir()) == [path]


def test_checksum_error_leaves_destination_uncreated(tmp_path):
    manifest = {"tiers": {"inference": ["first", "second"]},
                "artifacts": {name: archive(tmp_path, name, name) for name in ("first", "second")}}
    manifest["artifacts"]["second"]["sha256"] = "0" * 64
    destination = tmp_path / "release"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare(manifest, "inference", tmp_path, destination)
    assert not destination.exists()


def test_distinct_archive_roots_publish_into_a_single_destination(tmp_path):
    manifest = {"tiers": {"inference": ["first", "second"]},
                "artifacts": {name: archive(tmp_path, name, name) for name in ("first", "second")}}
    destination = tmp_path / "release"
    prepare(manifest, "inference", tmp_path, destination)
    assert (destination / "first/fold1.pt").read_text() == "first"
    assert (destination / "second/fold1.pt").read_text() == "second"


def test_strict_does_not_accept_empty_release(tmp_path):
    for name in ("labels", "structures/esmfold", "final_model", "feature_store", "baseline_reproduction_master_v6"):
        (tmp_path / name).mkdir(parents=True)
    for name in ("devset1010", "testset300", "testsetnew46"):
        (tmp_path / f"labels/{name}_binding_sites.csv").touch()
    for name in ("final_model", "feature_store"):
        (tmp_path / name / "manifest.json").write_text("{}")
    result = subprocess.run([sys.executable, str(ROOT / "scripts/check_release.py"),
                             "--base", str(tmp_path), "--strict"], capture_output=True, text=True)
    assert result.returncode == 1
    assert "ready" not in result.stdout
    assert "manuscript: incomplete" in result.stdout


def test_reordered_residues_are_rejected(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from reproduce_manuscript import validate_split

    official = pd.DataFrame({"prot_id": ["A"], "sequence": ["AC"]})
    frozen = pd.DataFrame({"prot_id": ["A", "A"], "resid": [2, 1], "aa": list("CA")})
    with pytest.raises(ValueError, match="residue indices"):
        validate_split(frozen, official, pd.Series(dtype=str), "TestSet300")


def test_manifest_inference_requires_checkpoint_files(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_release import checkpoint_inputs
    from reproduce_manuscript import load_profile

    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="missing, empty"):
        checkpoint_inputs(tmp_path, load_profile())


def test_metal_and_p2rank_thresholds_match_development_mcc(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from reproduce_manuscript import pooled_development_mcc_threshold, validate_development_thresholds

    dev = pd.DataFrame({
        "y_metal_binding": [0, 0, 1, 1],
        "p_metal__AdaBind": [0.1, 0.65, 0.75, 0.9],
        "p_pocket__P2Rank": [0.05, 0.2, 0.3, 0.4],
    })
    y = dev.y_metal_binding
    model = pooled_development_mcc_threshold(y, dev.p_metal__AdaBind)
    comparator = pooled_development_mcc_threshold(y, dev.p_pocket__P2Rank)
    config = {
        "label": "y_metal_binding",
        "threshold": model,
        "threshold_selection": "dev_oof_mcc_grid100",
        "comparator_threshold_selection": {"P2Rank": "development_mcc_grid100"},
        "methods": {"AdaBind": model, "P2Rank": comparator},
    }
    profile = {"profiles": {"metal": config}}
    validate_development_thresholds(dev, profile)
    config["methods"]["P2Rank"] = model
    with pytest.raises(ValueError, match="metal/P2Rank"):
        validate_development_thresholds(dev, profile)
    config["methods"]["P2Rank"] = comparator
    config["methods"]["AdaBind"] = comparator
    with pytest.raises(ValueError, match="metal/AdaBind"):
        validate_development_thresholds(dev, profile)
