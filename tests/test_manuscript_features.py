"""Regression checks for structure-backed batch features and trusted-cache reads."""
import pandas as pd
import pytest

from pbind.data import structures
from pbind.features.store import FEATURE_GROUPS, _load_legacy_file, _structures
from pbind.paths import Paths


def test_only_structure_backed_batch_features_receive_pdb(monkeypatch, tmp_path):
    calls = []
    structure = tmp_path / "Q9K943.pdb"
    monkeypatch.setattr(structures, "ensure_normalized_pdbs",
                        lambda *args, **kwargs: calls.append(kwargs["repack"]))
    monkeypatch.setattr(structures, "pdb_path", lambda *args: structure)
    paths = Paths(tmp_path, tmp_path)
    df = pd.DataFrame({"prot_id": ["Q9K943"], "sequence": ["AC"]})
    for block in ("ESMIF", "ESMIF_EF"):
        assert _structures(FEATURE_GROUPS[block], df, "TestSetNew46", paths, ["Q9K943"]) == [structure]
    assert _structures(FEATURE_GROUPS["ESM"], df, "TestSetNew46", paths, ["Q9K943"]) == [None]
    assert calls == ["never", "never"]


def test_unreadable_original_cache_is_reported_in_strict_mode(tmp_path):
    path = tmp_path / "corrupt.npy"
    path.write_bytes(b"invalid")
    assert _load_legacy_file(path) is None
    with pytest.raises(ValueError, match="Unreadable original feature cache"):
        _load_legacy_file(path, strict=True)
