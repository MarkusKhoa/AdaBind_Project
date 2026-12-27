"""Draw benchmark curves and paired per-protein metric distributions."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score

TASKS = {"metal": "Metal ions", "small": "Small molecules", "dna": "DNA", "rna": "RNA"}
SPLITS = ("TestSet300", "TestSetNew46")
COLORS = {"AdaBind": "#0072B2", "bindNode24": "#D55E00", "bindEmbed21DL": "#009E73", "ESMBind": "#CC79A7",
          "MetalBind": "#C38200", "P2Rank": "#595959", "AF2BIND": "#735394"}
STYLES = ("-", "--", "-.", ":", (0, (5, 2, 1, 2, 1, 2)), (0, (5, 4)), (0, (2, 2, 5, 2)))


def panel_label(axis, index):
    axis.text(-0.23, 1.13, chr(ord("a") + index), transform=axis.transAxes, fontweight="bold", fontsize=9)


def plot(curves: pd.DataFrame, proteins: pd.DataFrame, out: Path) -> None:
    with plt.rc_context({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(4, 4, figsize=(10, 9.3), layout="constrained")
        for i, (task, title) in enumerate(TASKS.items()):
            for j, split in enumerate(SPLITS):
                for k, kind in enumerate(("roc", "pr")):
                    axis = axes[i, 2*j+k]
                    subset = curves[curves.task.eq(task) & curves.scope.eq(split) & curves.curve.eq(kind)]
                    for position, (method, color) in enumerate(COLORS.items()):
                        points = subset[subset.method.eq(method)]
                        if not points.empty:
                            axis.plot(points.x, points.y, label=method, color=color,
                                      linestyle=STYLES[position], lw=1.1)
                    axis.set(xlim=(0, 1), ylim=(0, 1.02),
                             xlabel="False-positive rate" if kind == "roc" else "Recall",
                             ylabel="True-positive rate" if kind == "roc" else "Precision",
                             title=title + (" · AUROC" if kind == "roc" else " · AUPRC"))
                    if kind == "roc":
                        axis.plot([0, 1], [0, 1], lw=0.5, color="0.65", ls=":")
                    if j == 0 and kind == "pr":
                        axis.legend(frameon=False, fontsize=5.5, loc="upper right")
                    panel_label(axis, i*4 + 2*j+k)
        figure.savefig(out / "fig2_curves.pdf")
        plt.close(figure)

        figure, axes = plt.subplots(4, 4, figsize=(10, 8.8), layout="constrained")
        methods = ("AdaBind", "bindNode24", "bindEmbed21DL")
        rng = np.random.default_rng(2026)
        for i, (task, title) in enumerate(TASKS.items()):
            subset = proteins[proteins.task.eq(task) & proteins.scope.eq("TestSetNew46")]
            for j, metric in enumerate(("auroc", "mcc", "precision", "recall")):
                axis = axes[i, j]
                paired = subset.pivot(index="prot_id", columns="method", values=metric)
                values = [paired[m].dropna() for m in methods]
                axis.boxplot(values, showfliers=False, widths=0.5)
                tests = []
                for position, method in enumerate(methods, 1):
                    points = values[position-1]
                    axis.scatter(position + rng.uniform(-0.14, 0.14, len(points)), points,
                                 color=COLORS[method], s=7, alpha=0.7, linewidths=0)
                    if method != "AdaBind":
                        pair = paired[["AdaBind", method]].dropna()
                        if len(pair) >= 5:
                            difference = pair.AdaBind - pair[method]
                            p = wilcoxon(difference).pvalue if (difference != 0).any() else 1
                            tests.append(f"{method}: {p:.2g}")
                axis.set_xticks([1, 2, 3], methods, rotation=22)
                axis.set_title(f"{title} · {metric.upper() if j < 2 else metric.capitalize()} (n={len(values[0])})")
                axis.set_ylim(-1.04 if metric == "mcc" else -0.04, 1.18)
                axis.text(0.5, 0.98, " / ".join(tests), transform=axis.transAxes, ha="center", va="top", fontsize=5)
                panel_label(axis, i*4+j)
        figure.savefig(out / "fig2_test46_per_protein.pdf")
        plt.close(figure)


def plot_case_scores(frame: pd.DataFrame, threshold: float, out: Path) -> None:
    cases = {"Q32904": "Lhca3", "E1C9L3": "PsaK", "P17227": "PsaI", "Q01782": "PTR1"}
    with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(2, 2, figsize=(8, 4.2), layout="constrained")
        for i, (accession, label) in enumerate(cases.items()):
            axis = axes.flat[i]
            residues = frame[frame.prot_id.eq(accession)]
            positives = residues.y_small_binding.eq(1)
            p = residues.p_small__AdaBind
            called = p >= threshold
            ap = average_precision_score(positives, p)
            tp = int((positives & called).sum())
            axis.plot(residues.resid, p, lw=1.2, color=COLORS["AdaBind"], label="AdaBind")
            axis.axhline(threshold, lw=0.8, color="0.35", ls="--", label="Decision threshold")
            axis.scatter(residues.resid[positives], np.full(positives.sum(), -0.045),
                         marker="|", s=25, color=COLORS["bindNode24"], label="Annotated contact")
            axis.set(xlabel="Sequence position", ylabel="Binding probability", ylim=(-0.08, 1.02),
                     title=f"{label} ({accession}) · AUPRC {ap:.3f} · recovered {tp}/{positives.sum()}")
            panel_label(axis, i)
            if i == 0:
                axis.legend(frameon=False, fontsize=6, loc="upper right")
        figure.savefig(out / "fig_case_studies.pdf")
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    plot(pd.read_csv(args.results / "curves.csv"), pd.read_csv(args.results / "per_protein.csv"), args.results)
