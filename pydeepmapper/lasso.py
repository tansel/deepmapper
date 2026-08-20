"""L1 (LASSO) selection for the p >> n regime, with stability selection.

The existing linear_baseline fits an L2 logistic regression, which shrinks
every coefficient but sets none to zero, so it ranks features without
selecting them. In this package's usual regime (tens of thousands of features,
thousands of samples) an L1 penalty is the natural complement: it drives most
coefficients to exactly zero and returns a sparse set.

Two things matter for using it honestly here.

**A single LASSO fit is unstable when features are correlated.** Where several
genes carry the same signal, the penalty keeps one and zeros its neighbours,
and which one it keeps moves with the sample. That is the same redundancy the
rest of this package measures, so the fix is the one already used for
attribution: repeat over resamples and accumulate. `stability_select` refits
on bootstrap resamples and returns selection FREQUENCY per feature, which is
directly comparable to the attribution path's selection frequency and reuses
`accumulate.selection_frequency`.

**Pre-screening changes what the method can find.** Screening to the top-N
univariate features before the LASSO makes it fast, and guarantees it can
never surface a feature that is individually weak, which is precisely the
class this package exists to study. So `screen_k` defaults to None (no
screen), and when it is set the result records it.

Cost, measured on 3,600 x 62,710 sparse counts: a 30-resample stability run
plus a full fit takes about 25 seconds on one core. liblinear on sparse input
is far faster here than a dense-matrix estimate would suggest, so screening is
not needed for data of this size.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import accumulate as acc


@dataclass
class LassoFindings:
    """What a LASSO run found. Mirrors runner.Findings so callers can treat
    the two interchangeably where it makes sense."""
    n_features: int
    n_selected: int
    coefficients: List[float] = field(default_factory=list)
    selection_frequency: List[float] = field(default_factory=list)
    entry_order: List[int] = field(default_factory=list)
    feature_names: Optional[Sequence[str]] = None
    C_used: Optional[float] = None
    n_resamples: int = 0
    screen_k: Optional[int] = None
    stability_bound: Optional[float] = None

    def ranking(self, k: int) -> List[Tuple]:
        """Top-k as (name_or_index, selection_frequency, |coefficient|).

        Ordered by selection frequency then coefficient magnitude, which is
        the same key attribution uses, so the two rankings are comparable.
        """
        freq = self.selection_frequency or [0.0] * self.n_features
        coef = np.abs(self.coefficients) if len(self.coefficients) else np.zeros(self.n_features)
        idx = sorted(range(self.n_features), key=lambda i: (-freq[i], -coef[i]))[:k]
        out = []
        for i in idx:
            name = self.feature_names[i] if self.feature_names is not None else i
            out.append((name, freq[i], float(coef[i])))
        return out


def _l1_logreg(C: float, max_iter: int):
    """Build a pure-L1 logistic regression across sklearn versions.

    sklearn <=1.8 spells this `penalty="l1"`. 1.9 deprecates `penalty` in
    favour of `l1_ratio` and warns if both are implied. A signature check does
    NOT distinguish them, because 1.9 still carries `penalty` as a deprecated
    argument, so this reads the version.
    """
    try:
        from sklearn import __version__ as _v
        parts = _v.split(".")
        ver = (int(parts[0]), int(parts[1]))
    except Exception:
        ver = (0, 0)
    if ver >= (1, 9):
        return LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C,
                                  max_iter=max_iter)
    return LogisticRegression(penalty="l1", solver="liblinear", C=C,
                              max_iter=max_iter)


def _prep(X):
    """Standardise, keeping sparse input sparse (with_mean=False) so a
    62k-feature matrix does not become dense."""
    if sparse.issparse(X):
        return StandardScaler(with_mean=False).fit_transform(X.tocsr())
    return StandardScaler().fit_transform(np.asarray(X, dtype=np.float64))


def _screen(X, y, k: Optional[int]):
    """Optional univariate pre-screen. Returns column indices to keep."""
    if not k or k >= X.shape[1]:
        return np.arange(X.shape[1])
    Xc = X.tocsc() if sparse.issparse(X) else X
    m1 = np.asarray(Xc[y == 1].mean(axis=0)).ravel()
    m0 = np.asarray(Xc[y == 0].mean(axis=0)).ravel()
    return np.argsort(-np.abs(m1 - m0))[:k]


def fit(X, y, C: float = 0.05, feature_names: Optional[Sequence[str]] = None,
        screen_k: Optional[int] = None, max_iter: int = 2000) -> LassoFindings:
    """One L1 logistic fit. Fast, and unstable under correlated features:
    prefer `stability_select` for anything that will be reported."""
    y = np.asarray(y)
    cols = _screen(X, y, screen_k)
    Xs = _prep(X[:, cols] if not sparse.issparse(X) else X.tocsc()[:, cols])
    clf = _l1_logreg(C, max_iter).fit(Xs, y)
    coef_sub = clf.coef_.ravel()
    coef = np.zeros(X.shape[1])
    coef[cols] = coef_sub
    nz = int((coef != 0).sum())
    return LassoFindings(n_features=X.shape[1], n_selected=nz,
                         coefficients=[float(v) for v in coef],
                         feature_names=feature_names, C_used=C, screen_k=screen_k)


def path(X, y, Cs: Sequence[float] = (0.003, 0.01, 0.03, 0.1, 0.3),
         feature_names: Optional[Sequence[str]] = None,
         screen_k: Optional[int] = None) -> dict:
    """Regularisation path. Returns, per C, how many features survive and
    which entered at that step.

    The order in which features enter as the penalty relaxes is itself a
    ranking, and a different one from univariate strength: a feature enters
    early when it adds something the already-selected set lacks.
    """
    y = np.asarray(y)
    seen: set = set()
    out = {"Cs": list(Cs), "n_selected": [], "entered": [], "screen_k": screen_k}
    for C in Cs:
        f = fit(X, y, C=C, feature_names=feature_names, screen_k=screen_k)
        nz = {i for i, v in enumerate(f.coefficients) if v != 0}
        fresh = sorted(nz - seen)
        seen |= nz
        out["n_selected"].append(len(nz))
        out["entered"].append([feature_names[i] if feature_names is not None else i
                               for i in fresh])
    out["entry_order"] = [n for step in out["entered"] for n in step]
    return out


def stability_select(X, y, C: float = 0.05, n_resamples: int = 50,
                     sample_fraction: float = 0.5, seed: int = 0,
                     feature_names: Optional[Sequence[str]] = None,
                     screen_k: Optional[int] = None,
                     pi_threshold: float = 0.6) -> LassoFindings:
    """Refit on bootstrap resamples and count how often each feature survives.

    This is the form to report. A single LASSO fit under correlated features
    returns one arbitrary representative per correlated group; selection
    frequency across resamples returns the group.

    `pi_threshold` feeds `accumulate.stability_selection_bound`, giving the
    expected number of false selections at that threshold, so a claim about
    the selected set carries its own error bound.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    take = max(2, int(round(sample_fraction * n)))
    top_sets: List[List[int]] = []
    coefs = np.zeros(X.shape[1])
    for r in range(n_resamples):
        idx = rng.choice(n, take, replace=False)
        # keep both classes present, or the fit is meaningless
        if len(np.unique(y[idx])) < 2:
            continue
        Xi = X[idx].tocsr() if sparse.issparse(X) else X[idx]
        f = fit(Xi, y[idx], C=C, screen_k=screen_k)
        c = np.asarray(f.coefficients)
        top_sets.append([int(i) for i in np.nonzero(c)[0]])
        coefs += np.abs(c)
    freq = acc.selection_frequency(top_sets, X.shape[1]) if top_sets else [0.0] * X.shape[1]
    q = int(np.mean([len(s) for s in top_sets])) if top_sets else 0
    bound = acc.stability_selection_bound(pi_threshold, q, X.shape[1]) if q else None
    coefs = coefs / max(1, len(top_sets))
    n_sel = int(sum(1 for v in freq if v >= pi_threshold))
    return LassoFindings(n_features=X.shape[1], n_selected=n_sel,
                         coefficients=[float(v) for v in coefs],
                         selection_frequency=[float(v) for v in freq],
                         feature_names=feature_names, C_used=C,
                         n_resamples=len(top_sets), screen_k=screen_k,
                         stability_bound=bound)
