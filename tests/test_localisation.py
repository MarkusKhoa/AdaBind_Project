"""Residue-localisation metrics: hand-computed toy cases (no data, torch or GPU needed)."""
from __future__ import annotations

import numpy as np
import pytest

from pbind.evaluation.localisation import (
    localisation_summary,
    paired_difference,
    protein_localisation_table,
    protein_resamples,
)

KS = (1, 2, 3, 10)


def _toy():
    # A: 2 positives of 6; B: no positives (4 residues); C: tied scores (3 residues)
    y = np.array([1, 0, 1, 0, 0, 0] + [0, 0, 0, 0] + [0, 1, 0])
    p = np.array([.9, .8, .7, .1, .2, .3] + [.5, .6, .7, .8] + [.5, .5, .5])
    prot = np.array(["A"] * 6 + ["B"] * 4 + ["C"] * 3)
    return y, p, prot


def test_hand_computed_values():
    t = protein_localisation_table(*_toy(), ks=KS, threshold=0.65).set_index("prot_id")
    a = t.loc["A"]
    assert a.L == 6 and a.n_pos == 2
    assert a.AUPRC == pytest.approx((1 + 2 / 3) / 2)
    assert (a["P@1"], a["R@1"], a["hit@1"], a["FP@1"]) == (1.0, 0.5, 1.0, 0.0)
    assert (a["P@2"], a["R@2"], a["FP@2"]) == (0.5, 0.5, 1.0)
    assert (a["P@3"], a["R@3"]) == (pytest.approx(2 / 3), 1.0)
    # K > L: K_eff = L, so P@10 = 2/6 and four false positives
    assert (a["P@10"], a["R@10"], a["FP@10"]) == (pytest.approx(2 / 6), 1.0, 4.0)
    # threshold 0.65: 0.9, 0.8 and 0.7 are predicted, one of them (0.8) is a false positive
    assert a.n_pred_pos == 3 and a.fp_at_thr == 1


def test_negative_protein_has_no_recall_and_all_topk_are_false_positives():
    t = protein_localisation_table(*_toy(), ks=KS, threshold=0.65).set_index("prot_id")
    b = t.loc["B"]
    assert np.isnan(b.AUPRC) and np.isnan(b["R@2"]) and np.isnan(b["hit@2"])
    assert b["FP@2"] == 2 and b["FP@10"] == 4  # K_eff = min(K, L)
    assert b.n_pred_pos == 2 and b.fp_per_100 == pytest.approx(50.0) and b.any_pred == 1.0


def test_ties_are_broken_by_residue_order():
    t = protein_localisation_table(*_toy(), ks=KS).set_index("prot_id")
    assert t.loc["C", "P@1"] == 0.0  # first tied residue (a negative) wins the tie
    assert t.loc["C", "P@2"] == 0.5


def test_perfect_and_reversed_ranking():
    y = np.array([1, 1, 0, 0, 0])
    prot = np.zeros(5, int)
    s = np.array([.9, .8, .1, .2, .3])
    good = protein_localisation_table(y, s, prot, ks=(2,)).iloc[0]
    bad = protein_localisation_table(y, 1 - s, prot, ks=(2,)).iloc[0]
    assert good.AUPRC == 1.0 and good["P@2"] == 1.0 and good["R@2"] == 1.0
    assert bad.AUPRC == pytest.approx((1 / 4 + 2 / 5) / 2) and bad["P@2"] == 0.0 and bad["hit@2"] == 0.0


def test_macro_excludes_negative_proteins_and_burden_uses_only_them():
    t = protein_localisation_table(*_toy(), ks=KS, threshold=0.65)
    s = localisation_summary(t, counts=np.ones((3, len(t)))).set_index("metric")
    assert s.loc["macro_AUPRC", "n_protein"] == 2  # A and C; B has no positive
    assert s.loc["macro_AUPRC", "value"] == pytest.approx((t.AUPRC[0] + t.AUPRC[2]) / 2)
    assert s.loc["neg_FP@2", "n_protein"] == 1 and s.loc["neg_FP@2", "value"] == 2.0
    assert s.loc["neg_share_with_any_pred_at_thr", "value"] == 1.0
    assert "macro_FP@2" not in s.index
    # identical resamples -> zero spread, CI collapses onto the point value
    assert s.loc["macro_P@2", "sd"] == 0 and s.loc["macro_P@2", "ci_lo"] == s.loc["macro_P@2", "value"]


def test_bootstrap_is_deterministic_and_paired_difference_with_itself_is_zero():
    t = protein_localisation_table(*_toy(), ks=KS, threshold=0.65)
    c1, c2 = protein_resamples(len(t), 200, 2026), protein_resamples(len(t), 200, 2026)
    assert np.array_equal(c1, c2) and (c1.sum(axis=1) == len(t)).all()
    assert localisation_summary(t, c1).equals(localisation_summary(t, c2))
    d = paired_difference(t, t, c1)
    assert (d.value == 0).all() and (d.ci_lo == 0).all() and (d.ci_hi == 0).all()


def test_paired_difference_sign_and_alignment_check():
    y, p, prot = _toy()
    ta = protein_localisation_table(y, p, prot, ks=(1,))
    tb = protein_localisation_table(y, 1 - p, prot, ks=(1,))
    ones = np.ones((2, len(ta)))
    d = paired_difference(ta, tb, ones).set_index("metric")
    assert d.loc["macro_P@1", "value"] > 0
    with pytest.raises(ValueError):
        paired_difference(ta, tb.iloc[::-1].reset_index(drop=True), ones)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        protein_localisation_table(np.zeros(3), np.zeros(2), np.zeros(3))
