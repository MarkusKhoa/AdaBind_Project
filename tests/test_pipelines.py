"""End-to-end pipeline test on a fake Drive layout + compatible backend (tests/fake_gear).

Exercises the core workspace, feature, hypergraph, message-ablation, multiscale and metal stages,
then re-runs stages to check that everything is reused from cache.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pbind.pipelines import (core_hypergraph, features, locked_models, message_ablation, metal, open_workspace, screens)
from conftest import SIZES

def _tiny(spec):
    return replace(spec, local_train=replace(spec.local_train, epochs=1, patience=1, batch=512),
                   group_train=replace(spec.group_train, epochs=1, patience=1),
                   message_ablation=replace(spec.message_ablation, train=replace(spec.message_ablation.train, epochs=1, patience=1)))


def _ws(task, fake_base):
    base, local = fake_base
    ws = open_workspace(task, base=base, local=local, mount=False, install_requirements=False, device="cpu",
                        backend="gear")  # tests/fake_gear stands in for the Drive package
    if task in ("nuclear", "small"):
        ws.task = _tiny(ws.task)
    return ws


def test_precompute_all(fake_base):
    from pbind.pipelines.features import precompute_all

    base, local = fake_base
    assert precompute_all(base=base, local=local, backend="gear") == {"metal": "ok", "nuclear": "ok", "small": "ok"}
    for parts in (("nuclear_ultimate_v1", "nuclear_explicit_v1"), ("nuclear_ultimate_v1", "patch_hypergraph_v1"),
                  ("nuclear_v2_selective_multiscale", "selective_multiscale_patches"),
                  ("small_ultimate_v1", "small_explicit_v1"), ("small_ultimate_v1", "pocket_hypergraph_v1"),
                  ("small_multiscale_pockets_v1",)):
        assert len(list(base.joinpath("cache", *parts).rglob("*.npz"))) == sum(SIZES.values()), parts


def _mtimes(root: Path):
    return {p: p.stat().st_mtime_ns for p in root.rglob("fold*.pt")}


@pytest.mark.parametrize("task", ["nuclear", "small"])
def test_task_pipeline(task, fake_base):
    ws = _ws(task, fake_base)
    assert "EVO" in ws.available
    out = core_hypergraph.run_all(ws)
    assert out["insight"]["global_model"]
    message_ablation.message_ablation(ws)
    message_ablation.message_ablation_external(ws)
    locked_models.multiscale_screen(ws)
    locked_models.multiscale_external(ws)
    paper = locked_models.paper_report(ws)
    assert len(paper["headline"]) and Path(ws.paths.results_dir(ws.task.paper_root) /
                                           "FINAL_DECISION_AND_DEFINITIONS.json").exists()
    if task == "small":
        audit, _ = message_ablation.pocket_coverage_audit(ws)
        assert len(audit) == 1

    # second session: everything must come back from cache (no checkpoint rewritten)
    before = _mtimes(ws.paths.results)
    ws2 = _ws(task, fake_base)
    core_hypergraph.hypergraph_screen(ws2)
    core_hypergraph.architecture_screen(ws2)
    locked_models.paper_report(ws2)
    assert _mtimes(ws.paths.results) == before


def test_metal_pipeline(fake_base):
    wm = _ws("metal", fake_base)
    out = metal.run_all(wm, policy="one_se")
    assert wm.state["model"]["locked_model"] == "MLP" and "baselines" in out

def test_metal_inference(fake_base):
    from pbind.inference import run_metal_inference

    wm = _ws("metal", fake_base)
    metal.run_all(wm)  # writes the locked decision + the original run's fold prediction pkls
    with pytest.raises(FileNotFoundError, match="Missing metal fold checkpoints"):
        run_metal_inference(wm, "TestSet300", require_checkpoints=True)
    first = run_metal_inference(wm, "TestSet300")
    s = first["summary"]
    assert s["folds_trained_in_this_call"] == [1, 2, 3, 4, 5]  # fake run saved no weights -> trained once
    assert len(first["residues"]) == s["n_residues"] and set(first["metrics"].threshold_rule) == {
        "fixed_0.5", "dev_oof_f1_opt"}
    assert s["agreement_with_original_run"] is not None
    out = Path(s["output_dir"])
    assert (out / "residue_predictions.csv.gz").exists() and (out / "protein_summary.csv").exists()

    again = run_metal_inference(_ws("metal", fake_base), "TestSet300")  # new session: load only
    assert again["summary"]["folds_trained_in_this_call"] == []
    assert np.allclose(again["residues"].prob, first["residues"].prob)
    assert again["summary"]["dev_oof_f1_threshold"] == s["dev_oof_f1_threshold"]
