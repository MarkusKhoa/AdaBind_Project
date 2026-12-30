"""Regression tests for release extraction and strict validation."""
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

import pandas as pd
import pytest

from scripts.prepare_release import prepare, sha256

ROOT = Path(__file__).resolve().parents[1]


def test_publication_readme_matches_benchmark_profile():
    readme = (ROOT / "README.md").read_text()
    profile = json.loads((ROOT / "benchmark_profile.json").read_text())
    ligand_names = {"metal": "Metal ions", "small": "Small molecules", "dna": "DNA", "rna": "RNA"}
    expected = []
    for task, name in ligand_names.items():
        values = [profile["expected_tables"][scope][task]["AdaBind"]["AUPRC"][0]
                  for scope in ("TestSet300", "TestSetNew46")]
        expected.append(f"| {name} | {values[0]:.3f} | {values[1]:.3f} |")
    rows = re.findall(r"^\| (?:Metal ions|Small molecules|DNA|RNA) \| .*$", readme, re.MULTILINE)
    assert rows == expected
    assert not (ROOT / "REPRODUCIBILITY.md").exists()


def test_publication_manifest_indexes_consolidated_archives():
    distribution_path = ROOT / "release_artifacts.json"
    distribution = json.loads(distribution_path.read_text())
    release = json.loads((ROOT / "release_manifest.json").read_text())
    readme = (ROOT / "README.md").read_text()
    cff = (ROOT / "CITATION.cff").read_text()
    assert release["manifest_sha256"] == {
        "release_artifacts.json": sha256(distribution_path),
        "benchmark_profile.json": sha256(ROOT / "benchmark_profile.json"),
    }
    assert distribution["release_version"] == release["release_version"]
    assert f'version: {release["release_version"]}\n' in cff
    data_doi = distribution["resources"]["data_doi"]
    record = data_doi.removeprefix("10.5281/zenodo.")
    assert record.isascii() and record.isdecimal() and record != data_doi
    assert f"https://doi.org/{data_doi}" in readme
    assert f'doi: "{data_doi}"' in cff
    if software_doi := distribution["resources"].get("software_doi"):
        assert software_doi != data_doi
        assert f"https://doi.org/{software_doi}" in readme
        assert f'\ndoi: "{software_doi}"\n' in cff
    assert not re.search(r"drive\.google\.com|drive_file_id|\bv[23]\b",
                         readme + cff + distribution_path.read_text())
    artifacts = distribution["artifacts"]
    assert set(artifacts) == {
        "benchmark", "raw_data", "inference", "exact_structures", "training_inputs", "trained_models",
    }
    github_prefix = f'{distribution["source_repository"]}/releases/download/{release["release_version"]}/'
    for item in artifacts.values():
        filename = item["filename"]
        assert re.fullmatch(r"adabind_[a-z_]+\.(zip|tar\.gz)", filename)
        assert re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
        assert item["bytes"] > 0
        assert "parts" not in item
        assert item["github_download_url"] == github_prefix + filename
        assert filename in readme
        assert item["download_url"] == f"https://zenodo.org/records/{record}/files/{filename}?download=1"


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
    assert "benchmark: incomplete" in result.stdout


def test_reordered_residues_are_rejected(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from evaluate_benchmark import validate_split

    official = pd.DataFrame({"prot_id": ["A"], "sequence": ["AC"]})
    frozen = pd.DataFrame({"prot_id": ["A", "A"], "resid": [2, 1], "aa": list("CA")})
    with pytest.raises(ValueError, match="residue indices"):
        validate_split(frozen, official, pd.Series(dtype=str), "TestSet300")


def test_manifest_inference_requires_checkpoint_files(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_release import checkpoint_inputs
    from evaluate_benchmark import load_profile

    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="missing, empty"):
        checkpoint_inputs(tmp_path, load_profile())


def test_metal_and_p2rank_thresholds_match_development_mcc(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from evaluate_benchmark import pooled_development_mcc_threshold, validate_development_thresholds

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


def test_segmented_archive_is_reassembled_before_extraction(tmp_path):
    item = archive(tmp_path, "training", "training_bundle")
    original = tmp_path / item["filename"]
    payload = original.read_bytes()
    original.unlink()
    parts = [tmp_path / f"part-{i}" for i in range(2)]
    for file, content in zip(parts, (payload[:50], payload[50:])):
        file.write_bytes(content)
    item["parts"] = [{"filename": f.name, "sha256": sha256(f)} for f in parts]
    manifest = {"tiers": {"training": ["bundle"]}, "artifacts": {"bundle": item}}
    out = tmp_path / "output"
    prepare(manifest, "training", tmp_path, out)
    assert (out / "training_bundle/fold1.pt").read_text() == "training"
    parts[1].write_bytes(b"unexpected bytes")
    with pytest.raises(ValueError, match="part SHA-256 mismatch"):
        prepare(manifest, "training", tmp_path, out, force=True)
    assert (out / "training_bundle/fold1.pt").read_text() == "training"


def test_training_predictions_align_by_protein(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from training_workflow import align_scores

    table = pd.DataFrame({"prot_id": ["a", "a", "b"]})
    result = align_scores(table, np.array(["b", "a"]), np.array([.9, .2, .5]))
    np.testing.assert_array_equal(result, [.2, .5, .9])
    with pytest.raises(ValueError, match="expected proteins"):
        align_scores(table, np.array(["a", "a"]), np.array([.9, .2, .5]))


@pytest.mark.parametrize("checkpoint_dir", ["checkpoints", "final_model"])
def test_fold_writes_require_real_local_output_paths(tmp_path, monkeypatch, checkpoint_dir):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from training_inputs import output_dir

    path = tmp_path / "outputs"
    path.mkdir()
    stable = tmp_path / checkpoint_dir
    with pytest.raises(ValueError, match="separate local output"):
        output_dir(tmp_path, stable / "fold1.pt")
    stable.mkdir()
    (path / "fold1").symlink_to(stable)
    with pytest.raises(ValueError, match="separate local output"):
        output_dir(path, path / "fold1" / "checkpoint.pt")


def test_single_protein_uses_release_profile(tmp_path, monkeypatch):
    from pbind.inference.predictor import Predictor, predict

    metadata = {"profiles": {"release": {"metal": {"embeddings": ["ESM", "ESMIF"]}}}}
    (tmp_path / "manifest.json").write_text(json.dumps(metadata))
    assert Predictor(tmp_path, device="cpu").needs("metal") == ("ESM", "ESMIF")
    monkeypatch.setattr(Predictor, "predict", lambda self, *args: self.profile)
    assert predict("A" * 40, "metal", "query.pdb", tmp_path, device="cpu") == "release"


def test_af2bind_uses_published_operating_point():
    profile = json.loads((ROOT / "benchmark_profile.json").read_text())
    assert profile["profiles"]["small"]["methods"]["AF2BIND"] == pytest.approx(0.28)
    assert "0.4901" not in (ROOT / "benchmark_profile.json").read_text()
    for rel in (
        "overleaf/main_jcheminf.tex",
        "overleaf/tables/test300_full_jcheminf.tex",
        "overleaf/tables/test46_full_jcheminf.tex",
    ):
        path = ROOT / rel
        if path.exists():
            assert "0.4901" not in path.read_text()


def test_prepare_release_is_python310_compatible(tmp_path, monkeypatch):
    import hashlib
    import tarfile

    from scripts import prepare_release

    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"adabind-py310-check" * 1024)
    expected = hashlib.sha256(payload.read_bytes()).hexdigest()
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    assert prepare_release.sha256(payload) == expected

    tar_fp = tmp_path / "sample.tar.gz"
    with tarfile.open(tar_fp, "w:gz") as archive:
        archive.add(payload, arcname="sample/payload.bin")
    dest = tmp_path / "out"
    dest.mkdir()
    prepare_release.extract(tar_fp, dest)
    assert (dest / "sample/payload.bin").read_bytes() == payload.read_bytes()
