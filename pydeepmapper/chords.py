"""Gene chords: sets of individually weak genes, moving in both directions, that separate a
cell state once each member's direction is applied.

A classical signature is built from genes that are each convincing, read in one direction
and weighted equally. A chord's members are modest on their own (none is a marker), some
rise in the state and some fall, and the state is read as the mean of each member's z-score
multiplied by its sign. Summed without signs the members partly cancel: if a fraction p of
equally sized members move against the majority, an unsigned mean keeps a fraction 1 - 2p of
the signed mean's shift, so the gain from signing grows as p approaches one half.

This module is deliberately linear and needs numpy and scikit-learn only. It does not use a
network or attribution: in the GeneChords paper the 60 genes with the largest t statistic
separated a state as well as any attribution set, so the detector ranks by Welch t on a
training split, takes bands of weak genes below the markers, reads each band three ways on
data kept out of ranking (unweighted mean, signed mean, fitted logistic regression) and
compares the signed reading with random and abundance-matched gene sets of the same size.

Three rules the paper learned the hard way are built in:

* The split runs over a grouping variable (donor, patient, library) when one is given, so
  no cell from a scored group is used for ranking, signing or fitting. Splitting over cells
  is allowed but warned about, and so is a grouping that coincides with the label (one
  library per sorted population), because then the state cannot be told from the batch.
* Directions and gene ranks come from the training split only.
* A chord is reported as passing only when its signed mean beats every abundance-matched
  null set, because sets of abundant genes separate many states by abundance alone.

Typical use::

    from pydeepmapper.chords import GeneChordDetector
    det = GeneChordDetector(seed=0)
    findings = det.fit(X, y, genes, groups=donor)      # y in {0, 1}
    print(findings.summary())
    findings.chords[0].to_text("memory_chord.tsv")      # symbol, sign, AUC, mean difference
    findings.to_json("memory_chords.json")

and, to test a published chord on new data without any fitting::

    from pydeepmapper.chords import read_chord_text, score_chord
    members, signs = read_chord_text("memory_chord.tsv")
    s = score_chord(X_new, genes_new, members, signs)   # one score per cell
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["GeneChordDetector", "Chord", "ChordMember", "ChordFindings", "welch_t",
           "split_by_group", "score_chord", "read_chord_text"]


# ----------------------------------------------------------------------------- statistics

def welch_t(X, y) -> np.ndarray:
    """Welch t statistic of class 1 against class 0 for every column of X.

    Columns with no variance in either class get t = 0 rather than infinity.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    A, B = X[y == 1], X[y == 0]
    se = np.sqrt(A.var(0, ddof=1) / len(A) + B.var(0, ddof=1) / len(B))
    se[se == 0] = np.inf
    return (A.mean(0) - B.mean(0)) / se


def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def _auc_oriented(y, s) -> float:
    """AUC in whichever orientation scores higher. Used for the unweighted mean, whose
    direction is undefined, and for single genes."""
    a = _auc(y, s)
    return max(a, 1.0 - a)


def split_by_group(y, groups=None, test_fraction: float = 0.4, seed: int = 0
                   ) -> Tuple[np.ndarray, np.ndarray, str]:
    """Split cells into a training and a scored set.

    With ``groups`` (one donor, patient or library id per cell) whole groups are assigned
    to one side, so no cell from a scored group is used for ranking, signing or fitting.
    Without groups the split runs over cells and a warning says so, because any library or
    batch effect then sits on both sides and is indistinguishable from the state.

    Returns ``(train_idx, test_idx, description)``.
    """
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    if groups is None:
        warnings.warn("split runs over cells: library and batch effects sit on both sides "
                      "and cannot be told from the state; pass groups= when you can",
                      stacklevel=2)
        idx = rng.permutation(len(y))
        cut = int(round((1.0 - test_fraction) * len(y)))
        tr, te = np.sort(idx[:cut]), np.sort(idx[cut:])
        how = "cells"
    else:
        groups = np.asarray(groups)
        if len(groups) != len(y):
            raise ValueError("groups must have one entry per cell")
        uniq = np.array(sorted(set(groups.tolist())), dtype=object)
        labels_per_group = {g: set(y[groups == g].tolist()) for g in uniq}
        if all(len(s) == 1 for s in labels_per_group.values()):
            warnings.warn("every group carries a single label (for example one library per "
                          "sorted population): the label and the group coincide and the "
                          "split cannot separate them", stacklevel=2)
        if len(uniq) < 2:
            raise ValueError("need at least two groups to split on")
        rng.shuffle(uniq)
        n_te = max(1, int(round(test_fraction * len(uniq))))
        n_te = min(n_te, len(uniq) - 1)
        te_groups = set(uniq[:n_te].tolist())
        m = np.array([g in te_groups for g in groups.tolist()])
        tr, te = np.where(~m)[0], np.where(m)[0]
        how = f"groups ({len(uniq)} groups, {n_te} scored)"
    for name, part in (("training", tr), ("scored", te)):
        if len(set(y[part].tolist())) < 2:
            raise ValueError(f"the {name} split holds a single class; change the seed, the "
                             f"test fraction or the grouping")
    return tr, te, how


def _zscore_with(X_te, cols, mu, sd):
    sd = np.where(sd == 0, 1.0, sd)
    return (np.asarray(X_te[:, cols], dtype=np.float64) - mu) / sd


def score_chord(X, genes: Sequence[str], members: Sequence[str], signs: Sequence[int]
                ) -> np.ndarray:
    """Read a chord on a matrix with no fitting: the mean over members of sign times the
    z-score of that gene, standardised within ``X``.

    Members absent from ``genes`` are skipped with a warning. Returns one score per cell.
    """
    X = np.asarray(X)
    index = {g: i for i, g in enumerate(genes)}
    cols, sg = [], []
    missing = []
    for g, s in zip(members, signs):
        if g in index:
            cols.append(index[g]); sg.append(float(s))
        else:
            missing.append(g)
    if missing:
        warnings.warn(f"{len(missing)} chord members absent from this matrix: "
                      f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}",
                      stacklevel=2)
    if not cols:
        raise ValueError("no chord member is present in this matrix")
    sub = np.asarray(X[:, cols], dtype=np.float64)
    mu, sd = sub.mean(0), sub.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return (((sub - mu) / sd) * np.asarray(sg)).mean(1)


# ----------------------------------------------------------------------------- results

@dataclass
class ChordMember:
    """One gene of a chord. ``sign`` is +1 when the gene is higher in class 1 on the
    training split; ``auc_test`` is the gene's own separation on the scored split, in
    its better orientation; ``mean_diff_test`` is class 1 minus class 0 on the scored
    split, in the units of ``X``."""
    gene: str
    sign: int
    t_train: float
    auc_test: float
    mean_diff_test: float


@dataclass
class Chord:
    """A gene set read three ways on cells kept out of ranking, signing and fitting.

    ``auc_unweighted`` is the mean of z-scores in its better orientation; ``auc_signed`` is
    the signed mean with training-split directions, scored as is, so a chord whose
    directions do not transfer falls below 0.5; ``auc_fitted`` is a logistic regression on
    the members. ``p_minority`` is the fraction of members moving against the majority;
    ``predicted_keep`` is 1 - 2p, the fraction of the signed shift an unsigned mean should
    keep; ``observed_keep`` is (unweighted - 0.5) / (signed - 0.5). The null entries hold
    the signed-mean AUC of gene sets of the same size, drawn at random or matched one to
    one on mean expression, each with training-split signs. ``passes`` is true when the
    signed mean beats every matched null draw.
    """
    rank_band: Optional[Tuple[int, int]]
    members: List[ChordMember]
    p_minority: float
    auc_unweighted: float
    auc_signed: float
    auc_fitted: float
    sign_gain: float
    fitting_gain: float
    predicted_keep: float
    observed_keep: Optional[float]
    null_random: Dict[str, float]
    null_matched: Dict[str, float]
    passes: bool
    max_member_auc: float

    @property
    def genes(self) -> List[str]:
        return [m.gene for m in self.members]

    @property
    def signs(self) -> List[int]:
        return [m.sign for m in self.members]

    def to_text(self, path: Optional[str] = None) -> str:
        """The portable form: tab-separated ``gene, sign, auc_test, mean_diff_test`` with
        the readings in comment lines. Write to ``path`` when given; return the text."""
        band = f"ranks {self.rank_band[0]} to {self.rank_band[1]} by |t|" if self.rank_band \
            else "named set"
        lines = [f"# gene chord, {band}, {len(self.members)} members",
                 f"# signed mean AUC {self.auc_signed:.4f}, unweighted {self.auc_unweighted:.4f}, "
                 f"fitted {self.auc_fitted:.4f}, p against majority {self.p_minority:.3f}",
                 f"# matched null signed AUC mean {self.null_matched['mean']:.4f} "
                 f"(max {self.null_matched['max']:.4f}); passes: {self.passes}",
                 "gene\tsign\tauc_test\tmean_diff_test"]
        for m in self.members:
            lines.append(f"{m.gene}\t{m.sign:+d}\t{m.auc_test:.4f}\t{m.mean_diff_test:.4f}")
        text = "\n".join(lines) + "\n"
        if path:
            with open(path, "w") as fh:
                fh.write(text)
        return text


def read_chord_text(path: str) -> Tuple[List[str], List[int]]:
    """Read a chord written by :meth:`Chord.to_text`; returns ``(genes, signs)``."""
    genes, signs = [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("gene\t"):
                continue
            parts = line.split("\t")
            genes.append(parts[0]); signs.append(int(parts[1]))
    return genes, signs


@dataclass
class ChordFindings:
    """Everything one :meth:`GeneChordDetector.fit` produced, with the split recorded."""
    split_on: str
    n_train: int
    n_test: int
    n_genes: int
    n_eligible: int
    seed: int
    test_fraction: float
    detect_frac: float
    n_null: int
    chords: List[Chord] = field(default_factory=list)
    version: str = ""
    null_exclude_top: int = 0

    def summary(self) -> str:
        """A plain table of the readings, one chord per line."""
        head = (f"split on {self.split_on}: {self.n_train} training cells, {self.n_test} scored, "
                f"{self.n_eligible} of {self.n_genes} genes detected in >= {self.detect_frac:.0%} "
                f"of training cells\n"
                f"{'band':>12s} {'n':>4s} {'p':>6s} {'unweighted':>11s} {'signed':>8s} "
                f"{'fitted':>8s} {'gain':>7s} {'matched null':>13s} {'pass':>5s}")
        rows = [head]
        for c in self.chords:
            band = f"{c.rank_band[0]}-{c.rank_band[1]}" if c.rank_band else "named"
            rows.append(f"{band:>12s} {len(c.members):4d} {c.p_minority:6.3f} "
                        f"{c.auc_unweighted:11.4f} {c.auc_signed:8.4f} {c.auc_fitted:8.4f} "
                        f"{c.sign_gain:+7.3f} {c.null_matched['mean']:6.3f} "
                        f"(max {c.null_matched['max']:.3f}) {'yes' if c.passes else 'no':>5s}")
        return "\n".join(rows)

    def to_dict(self) -> dict:
        d = asdict(self)
        for c in d["chords"]:
            if c["rank_band"] is not None:
                c["rank_band"] = list(c["rank_band"])
        return d

    def to_json(self, path: Optional[str] = None) -> str:
        """The record: split, seed, every reading and every member. Write when ``path``
        is given; return the JSON text."""
        text = json.dumps(self.to_dict(), indent=2)
        if path:
            with open(path, "w") as fh:
                fh.write(text)
        return text


# ----------------------------------------------------------------------------- detector

class GeneChordDetector:
    """Find and test gene chords on a two-class contrast.

    Args:
        bands: rank bands by Welch |t| on the training split, 1-based and inclusive, each
            read as one candidate chord. The default skips the first 200 genes, which are
            the markers, and reads three bands of 200 weak genes, as in the paper.
        detect_frac: a gene is eligible when detected (count above zero) in at least this
            fraction of training cells.
        test_fraction: fraction of groups (or cells) scored rather than fitted on.
        n_null: random and matched null sets drawn per chord.
        n_bins: quantile bins of mean training expression used to match null sets.
        seed: seed for the split and the null draws.
        C: inverse regularisation strength of the fitted logistic regression.
        null_exclude_top: leave this many of the strongest genes by training-split |t| out
            of the pool the null sets are drawn from. With 0 (the default) a matched draw
            can contain markers, which makes the null harder to beat. With 200 the null
            is drawn from genes as weak as the bands themselves.
    """

    def __init__(self, bands: Sequence[Tuple[int, int]] = ((201, 400), (401, 600), (601, 800)),
                 detect_frac: float = 0.05, test_fraction: float = 0.4, n_null: int = 20,
                 n_bins: int = 20, seed: int = 0, C: float = 1.0, null_exclude_top: int = 0):
        for lo, hi in bands:
            if lo < 1 or hi < lo:
                raise ValueError(f"bad rank band {lo}-{hi}: bands are 1-based and inclusive")
        self.bands = [(int(lo), int(hi)) for lo, hi in bands]
        self.detect_frac = detect_frac
        self.test_fraction = test_fraction
        self.n_null = n_null
        self.n_bins = n_bins
        self.seed = seed
        self.C = C
        if null_exclude_top < 0:
            raise ValueError("null_exclude_top must be 0 or more")
        self.null_exclude_top = int(null_exclude_top)

    # -- helpers

    @staticmethod
    def _check_xy(X, y, genes):
        X = np.asarray(X)
        y = np.asarray(y).astype(int)
        if X.ndim != 2 or X.shape[0] != len(y):
            raise ValueError("X must be (n_cells, n_genes) and y one label per cell")
        if len(genes) != X.shape[1]:
            raise ValueError("genes must have one name per column of X")
        classes = sorted(set(y.tolist()))
        if classes != [0, 1]:
            raise ValueError(f"y must hold exactly the two classes 0 and 1 (class 1 is the "
                             f"state), got {classes}; recode a multi-class label as one "
                             f"state against the rest")
        return X, y, list(genes)

    def _prepare(self, X, y, genes, groups):
        X, y, genes = self._check_xy(X, y, genes)
        tr, te, how = split_by_group(y, groups, self.test_fraction, self.seed)
        Xtr, Xte = X[tr], X[te]
        detected = (Xtr > 0).mean(0) >= self.detect_frac
        eligible = np.where(detected)[0]
        if len(eligible) < 2:
            raise ValueError("fewer than two genes pass the detection rule on the training split")
        t = welch_t(Xtr, y[tr])
        mean_tr = np.asarray(Xtr, dtype=np.float64).mean(0)
        return X, y, genes, tr, te, how, eligible, t, mean_tr

    def _read(self, Xtr, ytr, Xte, yte, cols, t, rng, eligible, mean_tr, members_mask
              ) -> Tuple[dict, np.ndarray]:
        """The three readings for one gene set plus the two nulls; returns a dict and the
        signs used."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        cols = np.asarray(cols)
        d = np.sign(t[cols]); d[d == 0] = 1
        p = float(min((d > 0).mean(), (d < 0).mean()))
        mu = np.asarray(Xtr[:, cols], dtype=np.float64).mean(0)
        sd = np.asarray(Xtr[:, cols], dtype=np.float64).std(0)
        Zte = _zscore_with(Xte, cols, mu, sd)
        u = _auc_oriented(yte, Zte.mean(1))
        s = _auc(yte, (Zte * d).mean(1))
        mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=self.C))
        mdl.fit(Xtr[:, cols], ytr)
        f = _auc(yte, mdl.predict_proba(Xte[:, cols])[:, 1])

        # nulls: same size, training-split signs, signed mean, from eligible non-members
        pool = eligible[~members_mask[eligible]]
        if self.null_exclude_top:
            strong = eligible[np.argsort(-np.abs(t[eligible]), kind="stable")][:self.null_exclude_top]
            pool = np.setdiff1d(pool, strong)
        k = len(cols)
        rand, matched = [], []
        if len(pool) >= k and self.n_null > 0:
            q = np.quantile(mean_tr[eligible], np.linspace(0, 1, self.n_bins + 1))
            q[-1] += 1e-9
            bins = np.digitize(mean_tr, q[1:-1])
            need = np.bincount(bins[cols], minlength=self.n_bins)
            for _ in range(self.n_null):
                rc = rng.choice(pool, k, replace=False)
                rand.append(self._signed_auc(Xtr, Xte, yte, rc, t))
                mc = []
                for b, n_b in enumerate(need):
                    if not n_b:
                        continue
                    cand = pool[bins[pool] == b]
                    take = min(n_b, len(cand))
                    if take:
                        mc.extend(rng.choice(cand, take, replace=False).tolist())
                    short = n_b - take
                    if short:                       # bin exhausted: fill from neighbours
                        rest = np.setdiff1d(pool, np.asarray(mc, dtype=int))
                        order = np.argsort(np.abs(bins[rest] - b), kind="stable")
                        mc.extend(rest[order[:short]].tolist())
                matched.append(self._signed_auc(Xtr, Xte, yte, np.asarray(mc), t))
        else:
            warnings.warn("not enough eligible non-member genes for null sets of this size; "
                          "nulls skipped", stacklevel=3)

        def stats(v):
            if not v:
                return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
            return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)),
                    "n": len(v)}

        nm = stats(matched)
        passes = bool(matched) and s > nm["max"] and s > 0.5
        keep_obs = (u - 0.5) / (s - 0.5) if s > 0.5 else None
        out = {"p_minority": p, "auc_unweighted": u, "auc_signed": s, "auc_fitted": f,
               "sign_gain": s - u, "fitting_gain": f - s, "predicted_keep": 1.0 - 2.0 * p,
               "observed_keep": None if keep_obs is None else float(keep_obs),
               "null_random": stats(rand), "null_matched": nm, "passes": passes}
        return out, d

    def _signed_auc(self, Xtr, Xte, yte, cols, t) -> float:
        d = np.sign(t[cols]); d[d == 0] = 1
        mu = np.asarray(Xtr[:, cols], dtype=np.float64).mean(0)
        sd = np.asarray(Xtr[:, cols], dtype=np.float64).std(0)
        return _auc(yte, (_zscore_with(Xte, cols, mu, sd) * d).mean(1))

    @staticmethod
    def _members(genes, cols, d, t, Xte, yte) -> Tuple[List[ChordMember], float]:
        A, B = Xte[yte == 1], Xte[yte == 0]
        out, worst = [], 0.0
        for c, s in zip(cols, d):
            col = np.asarray(Xte[:, c], dtype=np.float64)
            a = _auc_oriented(yte, col) if col.std() > 0 else 0.5
            worst = max(worst, a)
            out.append(ChordMember(gene=str(genes[c]), sign=int(s), t_train=float(t[c]),
                                   auc_test=a,
                                   mean_diff_test=float(A[:, c].mean() - B[:, c].mean())))
        return out, worst

    # -- public

    def fit(self, X, y, genes: Sequence[str], groups=None) -> ChordFindings:
        """Rank genes on the training split, read each rank band as a chord on the scored
        split, and compare it with random and abundance-matched sets.

        Args:
            X: cells by genes, library-size normalised and log transformed, every gene kept.
            y: 0 or 1 per cell; 1 is the state being read.
            genes: one name per column.
            groups: donor, patient or library per cell; the split runs over these.
        """
        X, y, genes, tr, te, how, eligible, t, mean_tr = self._prepare(X, y, genes, groups)
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        order = eligible[np.argsort(-np.abs(t[eligible]), kind="stable")]
        rng = np.random.default_rng(self.seed + 1)
        chords: List[Chord] = []
        for lo, hi in self.bands:
            cols = order[lo - 1:hi]
            if len(cols) < 2:
                warnings.warn(f"rank band {lo}-{hi} is beyond the {len(order)} eligible genes; "
                              f"skipped", stacklevel=2)
                continue
            if len(cols) < hi - lo + 1:
                warnings.warn(f"rank band {lo}-{hi} truncated to {len(cols)} eligible genes",
                              stacklevel=2)
            mask = np.zeros(X.shape[1], bool); mask[cols] = True
            r, d = self._read(Xtr, ytr, Xte, yte, cols, t, rng, eligible, mean_tr, mask)
            members, worst = self._members(genes, cols, d, t, Xte, yte)
            chords.append(Chord(rank_band=(lo, hi), members=members, max_member_auc=worst, **r))
        from . import __version__
        return ChordFindings(split_on=how, n_train=len(tr), n_test=len(te), n_genes=X.shape[1],
                             n_eligible=int(len(eligible)), seed=self.seed,
                             test_fraction=self.test_fraction, detect_frac=self.detect_frac,
                             n_null=self.n_null, chords=chords, version=__version__,
                             null_exclude_top=self.null_exclude_top)

    def test_set(self, X, y, genes: Sequence[str], members: Sequence[str], groups=None,
                 signs: Optional[Sequence[int]] = None) -> Chord:
        """Read a named gene set (a published chord, a pathway, a ribosomal family) the same
        three ways, against the same nulls.

        With ``signs`` given, those directions are used and the training split serves only
        for standardisation, the fitted model and the nulls. Without ``signs`` the
        directions come from the training split. Members absent from ``genes`` are
        dropped with a warning.
        """
        X, y, genes, tr, te, how, eligible, t, mean_tr = self._prepare(X, y, genes, groups)
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        index = {g: i for i, g in enumerate(genes)}
        keep = [(g, i) for i, g in enumerate(members) if g in index]
        missing = [g for g in members if g not in index]
        if missing:
            warnings.warn(f"{len(missing)} members absent from genes: "
                          f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}",
                          stacklevel=2)
        if len(keep) < 2:
            raise ValueError("fewer than two members present in genes")
        cols = np.array([index[g] for g, _ in keep])
        t_used = t.copy()
        if signs is not None:
            signs = np.asarray(signs)
            if len(signs) != len(members):
                raise ValueError("signs must have one entry per member")
            t_used[cols] = np.where(signs[[i for _, i in keep]] >= 0, 1.0, -1.0)
        mask = np.zeros(X.shape[1], bool); mask[cols] = True
        rng = np.random.default_rng(self.seed + 1)
        r, d = self._read(Xtr, ytr, Xte, yte, cols, t_used, rng, eligible, mean_tr, mask)
        mem, worst = self._members(genes, cols, d, t, Xte, yte)
        return Chord(rank_band=None, members=mem, max_member_auc=worst, **r)
