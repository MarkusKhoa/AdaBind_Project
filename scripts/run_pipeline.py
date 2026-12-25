#!/usr/bin/env python
"""Run pipeline stages from the command line (Colab terminal / VM). Every stage resumes from cache.

Examples
    python scripts/run_pipeline.py nuclear --stages final_models      # final model only (reuses checkpoints)
    python scripts/run_pipeline.py nuclear --stages features family mechanism
    python scripts/run_pipeline.py small --stages all
    python scripts/run_pipeline.py metal --stages all --policy one_se
    PBIND_BASE=/data/Protein-binding-Phi python scripts/run_pipeline.py nuclear --stages features
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pbind.pipelines import (core_hypergraph, features, locked_models, message_ablation, metal, open_workspace, screens)  # noqa: E402

TASK_STAGES = {
    "structures": features.ensure_structures,
    "features": features.build_features,
    "audit": features.feature_audit,
    "family": screens.family_screen,
    "mechanism": screens.mechanism_ladder,
    "architecture": core_hypergraph.architecture_screen,
    "hypergraph": core_hypergraph.hypergraph_screen,
    "lock": core_hypergraph.global_lock,
    "external": core_hypergraph.external_evaluation,
    "baselines": core_hypergraph.baselines,
    "insight": core_hypergraph.insight_summary,
    "message_ablation": message_ablation.message_ablation,
    "message_ablation_external": message_ablation.message_ablation_external,
    "multiscale": locked_models.multiscale_screen,
    "multiscale_external": locked_models.multiscale_external,
    "paper": locked_models.paper_report,
    "locked_models": locked_models.final_models,
    "manifest": core_hypergraph.manifest,
}
ALL_TASK = ["features", "family", "mechanism", "architecture", "hypergraph", "lock", "external", "baselines", "insight",
            "message_ablation", "message_ablation_external", "multiscale", "multiscale_external", "paper", "manifest"]
# metal has its own stage set: every public pipelines.metal function callable as fn(ws). The two that need a
# second argument (ultimate_grid, compare_fold_predictions) are deliberately not exposed on the command line.
METAL_STAGES = ("audit", "family_screen", "component_screen", "combination_ladder", "model_family_screen",
                "graph_diagnostic", "final_lock", "final_external", "reproduction_report", "baselines",
                "manifest", "run_all", "ultimate_graph", "msa_batches", "evo_dev_cv", "historical_kan")


def valid_stages(task: str) -> tuple[str, ...]:
    return ("all", *(METAL_STAGES if task == "metal" else TASK_STAGES))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="stages\n"
               f"    nuclear / small   {' '.join(TASK_STAGES)}\n"
               f"    metal             {' '.join(METAL_STAGES)}\n"
    )
    ap.add_argument("task", choices=["nuclear", "small", "metal"])
    ap.add_argument("--stages", nargs="+", default=["all"],
                    help="one or more stage names, or 'all' (default). See the stage list below.")
    ap.add_argument("--base", default=None, help="project root (default: Drive / $PBIND_BASE)")
    ap.add_argument("--local", default=None, help="fast scratch dir (default: /content or <base>/_local)")
    ap.add_argument("--policy", default="best_mean", choices=["best_mean", "one_se"], help="metal lock policy")
    ap.add_argument("--no-evo", action="store_true")
    a = ap.parse_args()

    # Check the stage names BEFORE opening the workspace: that step loads the splits and the feature store,
    # so a typo used to cost minutes and then end in a bare KeyError.
    allowed = valid_stages(a.task)
    unknown = [s for s in a.stages if s not in allowed]
    if unknown:
        ap.error(f"invalid stage for task {a.task!r}: {', '.join(unknown)}\n"
                 f"valid stages: {', '.join(allowed)}")
    if "all" in a.stages and len(a.stages) > 1:
        ap.error("'all' cannot be combined with other stages")
    ws = open_workspace(a.task, base=a.base, local=a.local, attach_evo=not a.no_evo)
    if a.task == "metal":
        if a.stages == ["all"]:
            metal.run_all(ws, policy=a.policy)
        for s in a.stages:
            if s != "all":
                getattr(metal, s)(ws)
        return
    for s in (ALL_TASK if a.stages == ["all"] else a.stages):
        print(f"\n######## {a.task}: {s}")
        out = TASK_STAGES[s](ws)
        if hasattr(out, "head"):
            print(out.head(20).to_string())


if __name__ == "__main__":
    main()
