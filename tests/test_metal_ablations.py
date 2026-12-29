"""Unit and native end-to-end regression tests for metal-ion development ablations."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from conftest import private_base
from test_smoke import fake_pdb

from pbind.data.structures import parse_protein_residues
from pbind.features.api import FEATURE_GROUPS
from pbind.features.metal_sites import METAL_SITE_CTX_DIM, build_metal_site_context
from pbind.groups.bank import GROUP_BANKS
from pbind.groups.metal_sites import METAL_SITE_FEAT_DIM, build_metal_coordination_sites
from pbind.models.graph import (
    EDGE_FEAT_DIM,
    EDGE_FEATURE_NAMES,
    PureResidueGraph,
    ResidualResidueGraph,
    build_relation_graph,
    filter_edges,
)
from pbind.models.hypergraph import MetalSiteHypergraph
from pbind.pipelines import metal, metal_ablation, open_workspace
from pbind.training.graph_cv import GraphConfig
from pbind.training.loop import TrainConfig


def test_metal_site_context_shapes_bounds_and_registry(tmp_path):
    assert "METAL_SITE_CTX" in FEATURE_GROUPS
    group = FEATURE_GROUPS["METAL_SITE_CTX"]
    assert group.optional is True
    assert group.dim("METAL_SITE_CTX") == METAL_SITE_CTX_DIM

    seq = "ACDEFGHIKLMNPQRSTVWYHCD"
    pdb = tmp_path / "sample.pdb"
    fake_pdb(pdb, seq, chain="A")
    residues = parse_protein_residues(pdb, len(seq))
    arr = build_metal_site_context(residues, seq)

    assert arr.shape == (len(seq), METAL_SITE_CTX_DIM)
    assert arr.dtype == np.float32
    assert np.isfinite(arr).all()
    assert (arr >= 0.0).all() and (arr <= 1.0).all()
    for i, aa in enumerate(seq):
        assert arr[i, 31] == (1.0 if aa in "HCDE" else 0.0)


def test_metal_coordination_sites_bank_and_empty_case(tmp_path):
    assert "metal_coordination_sites" in GROUP_BANKS
    spec = GROUP_BANKS["metal_coordination_sites"]
    assert spec.group == "site"
    assert spec.feat_dim == METAL_SITE_FEAT_DIM
    assert spec.input_kind == "pdb"

    donor_seq = "HCDEMKGHCD"
    pdb_donors = tmp_path / "donors.pdb"
    fake_pdb(pdb_donors, donor_seq, chain="A")
    er, es, sf = build_metal_coordination_sites(pdb_donors, donor_seq, radius=15.0, max_donors=6)
    assert er.dtype == np.int64 and es.dtype == np.int64 and sf.dtype == np.float32
    assert len(er) == len(es) and len(er) > 0
    assert sf.ndim == 2 and sf.shape[1] == METAL_SITE_FEAT_DIM
    assert np.isfinite(sf).all()
    assert all(donor_seq[int(i)] in "HCDE" for i in er)

    no_donor_seq = "AAAGGGVVVLLL"
    pdb_empty = tmp_path / "empty.pdb"
    fake_pdb(pdb_empty, no_donor_seq, chain="A")
    er0, es0, sf0 = build_metal_coordination_sites(pdb_empty, no_donor_seq)
    assert er0.shape == (0,) and es0.shape == (0,) and sf0.shape == (0, METAL_SITE_FEAT_DIM)


@pytest.mark.parametrize("encoder_mode,moe", [("gated", False), ("attention", False), ("gated", True)])
def test_metal_site_hypergraph_modes_and_gradients(encoder_mode, moe):
    dims = {"ESM": 16, "COORDINATION": 12}
    model = MetalSiteHypergraph(dims, static_dim=METAL_SITE_FEAT_DIM, encoder_mode=encoder_mode,
                                latent=24, moe=moe, experts=3)
    assert 0.04 < model.alpha < 0.06
    mods = {"ESM": torch.randn(10, 16), "COORDINATION": torch.randn(10, 12)}
    er = torch.tensor([0, 2, 2, 5], dtype=torch.long)
    es = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    sf = torch.randn(2, METAL_SITE_FEAT_DIM)

    out = model(mods, er, es, sf)
    assert out.shape == (10,) and torch.isfinite(out).all()
    out.sum().backward()
    assert model.alpha_logit.grad is not None

    empty_out = model(mods, torch.zeros((0,), dtype=torch.long), torch.zeros((0,), dtype=torch.long),
                      torch.zeros((0, METAL_SITE_FEAT_DIM)))
    assert empty_out.shape == (10,) and torch.isfinite(empty_out).all()


def test_relation_graph_features_filters_and_models(tmp_path):
    assert len(EDGE_FEATURE_NAMES) == EDGE_FEAT_DIM == 18
    seq = "HCDEMKGHCDAA"
    pdb = tmp_path / "graph.pdb"
    fake_pdb(pdb, seq, chain="A")
    residues = parse_protein_residues(pdb, len(seq))
    graph = build_relation_graph(residues)

    ei, ea = graph["edge_index"], graph["edge_attr"]
    assert graph["n"] == len(seq)
    assert ei.shape[0] == 2 and ea.shape == (ei.shape[1], EDGE_FEAT_DIM)
    assert ei.shape[1] > 0 and np.isfinite(ea).all()

    ei_rich, ea_rich = filter_edges(ei, ea, "rich")
    ei_donor, ea_donor = filter_edges(ei, ea, "donor")
    assert ei_rich.shape == ei.shape and ei_donor.shape[1] <= ei_rich.shape[1]
    assert ea_donor.shape == (ei_donor.shape[1], EDGE_FEAT_DIM)
    with pytest.raises(ValueError, match="Unsupported edge mode"):
        filter_edges(ei, ea, "invalid")

    x = torch.randn(len(seq), 20)
    ei_t, ea_t = torch.from_numpy(ei), torch.from_numpy(ea)
    for model in (PureResidueGraph(20, hidden=32, edge_hidden=16, layers=2),
                  ResidualResidueGraph(20, hidden=32, edge_hidden=16, layers=2)):
        logits = model(x, ei_t, ea_t)
        assert logits.shape == (len(seq),) and torch.isfinite(logits).all()
        logits.sum().backward()
        empty_logits = model(x, torch.empty((2, 0), dtype=torch.long), torch.empty((0, EDGE_FEAT_DIM)))
        assert empty_logits.shape == (len(seq),) and torch.isfinite(empty_logits).all()


def test_native_metal_graph_diagnostic_and_ablation_pipelines(tiny_esm, fake_base, tmp_path_factory):
    pytest.importorskip("transformers")
    base, local = private_base(fake_base, tmp_path_factory, "metal_ablation")
    ws = open_workspace(
        "metal", base=base, local=local, mount=False, device="cpu",
        attach_evo=False, attach_esmif=False, backend="native", models=("MLP",),
        feature_groups=["AA", "ESM", "ATOM_CHEM", "MULTI2", "METAL_SITE_CTX"],
    )
    ws.ctx.cfg = replace(ws.ctx.cfg, neural_epochs=2, neural_patience=1)
    assert ws.gear.graph is not None

    fast_graph = GraphConfig(hidden=16, edge_hidden=8, layers=1, epochs=2, patience=1, proteins_per_batch_cpu=4)
    ws.state["representation"] = {
        "locked_representation": "ESM+Atomic+Chem+MULTI2",
        "locked_blocks": ["ESM", "ATOM", "CHEM", "METALSPEC", "ELEC3D", "TOPO", "SOLV", "SEQMOTIF"],
    }
    diag_cv, diag_ext = metal.graph_diagnostic(ws, include_esm=False, cfg=fast_graph)
    assert len(diag_cv) == 2 and len(diag_ext) == 4
    assert (ws.run_dir() / "graph_cv.csv").is_file()

    rep_res = metal_ablation.structural_representation_screen(ws)
    assert set(rep_res["summary"].representation) == {"ESM+Coordination", "ESM+Coordination+SiteContext"}

    fast_fusion = TrainConfig(batch=64, epochs=2, patience=1, seed=2026, seed_offset=0)
    fusion_res = metal_ablation.multimodal_fusion_screen(
        ws, archs=("ConcatMLP", "ModalityAttention"), train_cfg=fast_fusion,
    )
    assert len(fusion_res["summary"]) == 2
    assert (ws.results_dir("metal_ablations") / "multimodal_fusion_cv.csv").is_file()

    fast_hg = TrainConfig(batch=4, epochs=2, patience=1, seed=2026, seed_offset=100)
    hg_res = metal_ablation.site_hypergraph_screen(
        ws, names=("MetalSiteHG_Gated", "MetalSiteHG_Attention"), train_cfg=fast_hg,
    )
    assert len(hg_res["summary"]) == 2
    assert (ws.results_dir("metal_ablations") / "site_hypergraph_cv.csv").is_file()

    graph_res = metal_ablation.residue_graph_screen(ws, cfg=fast_graph)
    assert set(graph_res["cv"].representation) == {"ResidualGraph_Locked_Rich", "ResidualGraph_Locked_Donor"}
    assert (ws.results_dir("metal_ablations") / "residue_graph_cv.csv").is_file()
