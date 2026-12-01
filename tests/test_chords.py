"""Tests for pydeepmapper.chords on synthetic data with a planted chord.

The planted contrast: ten marker genes shift by two standard deviations, forty chord genes
shift by 0.35 standard deviations with half rising and half falling, the rest are noise.
Eight donors each add their own offset to every gene, so a split over donors has to cope
with a donor effect larger than the chord shift.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydeepmapper import chords as C  # noqa: E402

N_CELLS, N_GENES, N_MARK, N_CHORD, N_DONOR = 1600, 400, 10, 40, 8


def planted(seed=0, p_minority=0.5, chord_shift=0.35):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, N_CELLS)
    donor = rng.integers(0, N_DONOR, N_CELLS)
    X = rng.normal(0, 1, (N_CELLS, N_GENES)) + 3.0          # log-like, mostly detected
    X += rng.normal(0, 0.5, (N_DONOR, N_GENES))[donor]       # donor offsets
    X[:, :N_MARK] += 2.0 * y[:, None]
    n_down = int(round(p_minority * N_CHORD))
    d = np.ones(N_CHORD); d[:n_down] = -1
    X[:, N_MARK:N_MARK + N_CHORD] += chord_shift * d * y[:, None]
    X[X < 0] = 0
    genes = [f"MK{i}" for i in range(N_MARK)] + [f"CH{i}" for i in range(N_CHORD)] + \
            [f"G{i}" for i in range(N_GENES - N_MARK - N_CHORD)]
    return X, y, donor, genes, d


def test_split_by_group_keeps_groups_on_one_side():
    X, y, donor, genes, _ = planted()
    tr, te, how = C.split_by_group(y, donor, test_fraction=0.25, seed=3)
    assert not set(donor[tr]) & set(donor[te])
    assert len(set(donor[te])) == 2 and how.startswith("groups")
    assert len(tr) + len(te) == N_CELLS and not set(tr) & set(te)


def test_split_over_cells_warns_and_label_group_coincidence_warns():
    X, y, donor, genes, _ = planted()
    with pytest.warns(UserWarning, match="over cells"):
        C.split_by_group(y, None, 0.4, 0)
    libraries = y * 4 + np.arange(N_CELLS) % 4      # four libraries per class, one class each
    with pytest.warns(UserWarning, match="coincide"):
        C.split_by_group(y, libraries, 0.5, 0)


def test_detector_finds_the_planted_chord():
    X, y, donor, genes, d = planted(p_minority=0.5)
    det = C.GeneChordDetector(bands=((N_MARK + 1, N_MARK + N_CHORD),), n_null=10, seed=1)
    f = det.fit(X, y, genes, groups=donor)
    assert len(f.chords) == 1
    c = f.chords[0]
    planted_names = set(genes[N_MARK:N_MARK + N_CHORD])
    assert len(planted_names & set(c.genes)) >= 30            # the band is the chord
    assert c.auc_signed > 0.85
    assert c.auc_unweighted < 0.65                            # p = 0.5 cancels
    assert c.sign_gain > 0.2
    assert abs(c.auc_fitted - c.auc_signed) < 0.08           # weights add little
    assert c.passes and c.null_matched["max"] < c.auc_signed
    assert c.max_member_auc < 0.75                            # no member is a marker
    # signs recovered for members that are planted
    truth = {genes[N_MARK + i]: int(d[i]) for i in range(N_CHORD)}
    agree = sum(m.sign == truth[m.gene] for m in c.members if m.gene in truth)
    assert agree >= 0.9 * sum(m.gene in truth for m in c.members)


def test_one_minus_two_p_relation_holds_for_a_one_directional_set():
    X, y, donor, genes, _ = planted(p_minority=0.0)
    det = C.GeneChordDetector(bands=((N_MARK + 1, N_MARK + N_CHORD),), n_null=5, seed=2)
    c = det.fit(X, y, genes, groups=donor).chords[0]
    assert c.p_minority < 0.15 and c.predicted_keep > 0.7
    assert abs(c.auc_unweighted - c.auc_signed) < 0.05      # nothing cancels, so no gain


def test_named_set_with_given_signs_and_flipped_signs():
    X, y, donor, genes, d = planted()
    det = C.GeneChordDetector(n_null=5, seed=0)
    members = genes[N_MARK:N_MARK + N_CHORD]
    good = det.test_set(X, y, genes, members, groups=donor, signs=d.astype(int))
    bad = det.test_set(X, y, genes, members, groups=donor, signs=(-d).astype(int))
    assert good.rank_band is None and good.auc_signed > 0.85
    assert bad.auc_signed < 0.15                              # plain AUC exposes wrong signs
    with pytest.warns(UserWarning, match="absent"):
        det.test_set(X, y, genes, members + ["NOTAGENE"], groups=donor)


def test_text_round_trip_and_score_chord():
    X, y, donor, genes, d = planted()
    det = C.GeneChordDetector(bands=((N_MARK + 1, N_MARK + N_CHORD),), n_null=0, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = det.fit(X, y, genes, groups=donor).chords[0]
    path = os.path.join(os.path.dirname(__file__), "_chord_tmp.tsv")
    try:
        c.to_text(path)
        g, s = C.read_chord_text(path)
    finally:
        os.remove(path)
    assert g == c.genes and s == c.signs
    from sklearn.metrics import roc_auc_score
    score = C.score_chord(X, genes, g, s)
    assert roc_auc_score(y, score) > 0.85


def test_findings_json_and_summary():
    X, y, donor, genes, _ = planted()
    det = C.GeneChordDetector(bands=((N_MARK + 1, N_MARK + N_CHORD), (100, 150)), n_null=3)
    f = det.fit(X, y, genes, groups=donor)
    import json
    rec = json.loads(f.to_json())
    assert rec["split_on"].startswith("groups") and len(rec["chords"]) == 2
    assert rec["chords"][0]["rank_band"] == [N_MARK + 1, N_MARK + N_CHORD]
    assert "signed" in f.summary() and f.summary().count("\n") == 2 + 1


def test_rejects_multiclass_and_bad_bands():
    X, y, donor, genes, _ = planted()
    with pytest.raises(ValueError, match="two classes"):
        C.GeneChordDetector().fit(X, y + (np.arange(N_CELLS) % 3 == 0), genes, groups=donor)
    with pytest.raises(ValueError, match="rank band"):
        C.GeneChordDetector(bands=((0, 10),))


def test_null_exclude_top_removes_markers_from_the_pool():
    X, y, donor, genes, _ = planted()
    band = ((N_MARK + 1, N_MARK + N_CHORD),)
    full = C.GeneChordDetector(bands=band, n_null=5, seed=1).fit(X, y, genes, groups=donor)
    weak = C.GeneChordDetector(bands=band, n_null=5, seed=1,
                               null_exclude_top=N_MARK).fit(X, y, genes, groups=donor)
    assert full.null_exclude_top == 0 and weak.null_exclude_top == N_MARK
    # the band itself is unchanged; only the null pool differs
    assert full.chords[0].auc_signed == weak.chords[0].auc_signed
    assert weak.chords[0].null_matched["n"] == 5
    # with the markers out of the pool the null cannot lean on them
    assert weak.chords[0].null_random["mean"] <= full.chords[0].null_random["mean"] + 0.05
    with pytest.raises(ValueError):
        C.GeneChordDetector(null_exclude_top=-1)
