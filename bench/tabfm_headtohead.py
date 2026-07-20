"""TabFM / XGBoost vs DeepMapper head-to-head, classification metrics (exploration).

Adds two tabular classification METHODS alongside DeepMapper's differentiable
backbones and compares them on the four-way CD4 T-subtype task
(Helper / Treg / Naive / Memory):
  - TabFM: the Google-Research tabular foundation model (in-context learning).
  - XGBoost: gradient-boosted trees, the classical tabular baseline.

Why these are *methods*, not backbones: DeepMapper's backbone registry holds
differentiable torch modules (integrated-gradients attribution needs them).
TabFM and XGBoost are scikit-learn-style estimators with no differentiable
head, so they sit beside `linear_baseline`, not inside `backbones.build`.

Why XGBoost matters here: trees are ~linear in the number of features and do
embedded feature selection, so unlike TabFM they CAN ingest the full ~33k
unfiltered genes directly. That makes all-gene XGBoost the closest classical
competitor to DeepMapper's no-filter thesis, and its Gini/gain importances are
a tree-based analogue of DeepMapper's attribution. So XGBoost runs in BOTH
regimes: the fair HVG-2000 column and the native full-gene column.

Feature regime (the caveat, stated plainly): DeepMapper's thesis is NO gene
filtering (~33k genes). TabFM is a tabular model built for tens-to-hundreds
of features; at 33k it is computationally impractical. So this bench reduces
to HVG-2000 for a FAIR same-features comparison, and separately reports
DeepMapper on the FULL feature set (its native regime) that TabFM cannot
practically enter. That gap is a finding.

Memory regime (the second caveat): TabFM predicts by in-context learning, so
one forward holds the entire training context and peak memory scales with
(context rows x features). On a 24GB unified-memory Mac even a single ensemble
member over the full HVG-2000 context needs a ~13GB Metal buffer and aborts.
TabFM already subsamples per member; we cap it to 400 context rows and 300
features so a member fits (see TABFM_MAX_ROWS / TABFM_MAX_FEATURES). DeepMapper
trains on all 1120 context cells x 2000 features. That asymmetry is itself the
finding: a tabular FM cannot take the full single-cell context.

Run: conda run --no-capture-output -n deepmapper python -u bench/tabfm_headtohead.py
Out: results/tabfm/tabfm_headtohead.json
"""
from __future__ import annotations
import os, sys, json, time, warnings
sys.path.insert(0, "."); warnings.filterwarnings("ignore")
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from pydeepmapper.io import load_10x_populations, highly_variable_subset
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.evaluate import evaluate

OUT = "results/tabfm"; os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]
TEST_SIZE = 0.3
N_PER_CLASS = 400
HVG = 2000
DM_BACKBONES = ["linear", "cnn_small"]     # DeepMapper methods (differentiable)
# TabFM speed knobs (CPU-bound otherwise): the default 32-member test-time
# ensemble is ~32x the needed work; MPS + a small ensemble makes it practical.
TABFM_DEVICE = os.environ.get("TABFM_DEVICE", "mps")
TABFM_N_EST = int(os.environ.get("TABFM_N_EST", "8"))
# batch_size here is how many ENSEMBLE MEMBERS forward at once (not test rows).
# Forwarding several members together at once overflows the MPS memory watermark,
# so keep it at 1: members go one at a time, same result, far less peak memory.
TABFM_BATCH = int(os.environ.get("TABFM_BATCH", "1"))
# TabFM does in-context learning: every predict holds the whole training context
# in one forward, so peak memory scales with (context rows x features). On a 24GB
# unified-memory Mac even a single member over 1120 context cells x 2000 HVG needs
# a ~13GB Metal buffer and aborts. TabFM already subsamples per member (its default
# is max_num_features=500); we cap context rows and features so one member fits.
# This is a real property of the model, and it is part of the finding, not a
# workaround we hide: a tabular FM cannot take the full single-cell context.
TABFM_MAX_ROWS = int(os.environ.get("TABFM_MAX_ROWS", "400"))
TABFM_MAX_FEATURES = int(os.environ.get("TABFM_MAX_FEATURES", "300"))
# XGBoost: histogram tree method scales to the full ~33k genes on CPU. No feature
# cap needed (trees pick splits and ignore uninformative genes), which is exactly
# why it can enter the native full-gene regime that TabFM cannot.
XGB_N_EST = int(os.environ.get("XGB_N_EST", "300"))
XGB_MAX_DEPTH = int(os.environ.get("XGB_MAX_DEPTH", "6"))
XGB_LR = float(os.environ.get("XGB_LR", "0.1"))
SPECS = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
         ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]


def log(m): print(m, flush=True)


def macro_ovr_auc(y_true, proba, n_classes):
    Y = np.eye(n_classes)[np.asarray(y_true)]
    try:
        return float(roc_auc_score(Y, proba, average="macro", multi_class="ovr"))
    except Exception:
        return float("nan")


def run_deepmapper(kind, X, y, classes, seed):
    cfg = DeepMapperConfig(n_passes=5, epochs=15, seed=seed,
                           backbone=BackboneSpec(kind=kind))
    r = evaluate(X, y, cfg, class_names=classes, test_size=TEST_SIZE, seed=seed)
    proba = np.asarray(r.y_proba)
    return {"acc": r.accuracy, "macro_f1": r.macro_f1,
            "auc": macro_ovr_auc(r.y_true, proba, len(classes))}


def run_tabfm(model, X, y, classes, seed):
    # replicate evaluate()'s exact split so the comparison is on identical cells
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=seed)
    from tabfm import TabFMClassifier
    clf = TabFMClassifier(model=model, n_estimators=TABFM_N_EST, batch_size=TABFM_BATCH,
                          max_num_rows=TABFM_MAX_ROWS, max_num_features=TABFM_MAX_FEATURES)
    clf.fit(X[tr], y[tr])
    proba = np.asarray(clf.predict_proba(X[te]))
    pred = proba.argmax(1)
    return {"acc": float(accuracy_score(y[te], pred)),
            "macro_f1": float(f1_score(y[te], pred, average="macro", zero_division=0)),
            "auc": macro_ovr_auc(y[te], proba, len(classes))}


def run_xgboost(X, y, classes, seed):
    # same split as evaluate()/run_tabfm so every method scores identical cells
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=seed)
    from xgboost import XGBClassifier
    clf = XGBClassifier(n_estimators=XGB_N_EST, max_depth=XGB_MAX_DEPTH,
                        learning_rate=XGB_LR, subsample=0.8, colsample_bytree=0.8,
                        tree_method="hist", objective="multi:softprob",
                        num_class=len(classes), n_jobs=-1, random_state=seed,
                        eval_metric="mlogloss")
    clf.fit(X[tr], y[tr])
    proba = np.asarray(clf.predict_proba(X[te]))
    pred = proba.argmax(1)
    return {"acc": float(accuracy_score(y[te], pred)),
            "macro_f1": float(f1_score(y[te], pred, average="macro", zero_division=0)),
            "auc": macro_ovr_auc(y[te], proba, len(classes))}


def run_method(m, X, y, classes, seed, tabfm_model):
    if m == "tabfm":
        return run_tabfm(tabfm_model, X, y, classes, seed)
    if m == "xgboost":
        return run_xgboost(X, y, classes, seed)
    return run_deepmapper(m, X, y, classes, seed)


def summarize(runs):
    keys = ("acc", "macro_f1", "auc")
    return {k + "_mean": round(float(np.mean([r[k] for r in runs])), 3) for k in keys} | \
           {k + "_sd": round(float(np.std([r[k] for r in runs])), 3) for k in keys}


def main():
    t0 = time.time()
    ds = load_10x_populations(SPECS, normalize=True, n_per_class=N_PER_CLASS, seed=0)
    classes = list(map(str, ds.label_names))
    Xfull = np.asarray(ds.X, dtype=np.float32); y = ds.y.astype(np.int64)
    sub, _keep = highly_variable_subset(ds, n_top_genes=HVG)
    Xhvg = np.asarray(sub.X, dtype=np.float32)
    log(f"CD4 4-class: {Xfull.shape[0]} cells, full={Xfull.shape[1]} genes, "
        f"hvg={Xhvg.shape[1]} ({time.time()-t0:.0f}s)")

    from tabfm import tabfm_v1_0_0_pytorch as T
    try:
        model = T.load(device=TABFM_DEVICE)
    except Exception as e:
        log(f"tabfm {TABFM_DEVICE} load failed ({type(e).__name__}); falling back to cpu")
        model = T.load(device="cpu")
    log(f"tabfm loaded on {TABFM_DEVICE} (n_est={TABFM_N_EST}) ({time.time()-t0:.0f}s)")

    fair = {}   # same HVG-2000 features for every method
    for m in DM_BACKBONES + ["tabfm", "xgboost"]:
        runs = []
        for s in SEEDS:
            r = run_method(m, Xhvg, y, classes, s, model)
            runs.append(r)
            log(f"  [hvg] {m:10} seed {s}: acc={r['acc']:.3f} f1={r['macro_f1']:.3f} "
                f"auc={r['auc']:.3f} ({time.time()-t0:.0f}s)")
        fair[m] = summarize(runs)

    # NATIVE full feature set (~33k genes). DeepMapper's thesis regime; XGBoost
    # can enter it too (trees are ~linear in features); TabFM cannot practically.
    native = {}
    for m in DM_BACKBONES + ["xgboost"]:
        runs = [run_method(m, Xfull, y, classes, s, model) for s in SEEDS]
        native[m] = summarize(runs)
        log(f"  [full] {m:10}: acc={native[m]['acc_mean']:.3f} "
            f"auc={native[m]['auc_mean']:.3f} ({time.time()-t0:.0f}s)")

    res = {"task": "cd4_4class_helper_treg_naive_memory", "seeds": SEEDS,
           "cells": int(Xfull.shape[0]), "genes_full": int(Xfull.shape[1]),
           "genes_hvg": int(Xhvg.shape[1]),
           "fair_hvg2000": fair, "deepmapper_native_full": native,
           "tabfm_context_cap": {"max_rows": TABFM_MAX_ROWS,
                                 "max_features": TABFM_MAX_FEATURES,
                                 "n_estimators": TABFM_N_EST, "device": TABFM_DEVICE},
           "xgboost_config": {"n_estimators": XGB_N_EST, "max_depth": XGB_MAX_DEPTH,
                              "learning_rate": XGB_LR, "tree_method": "hist"},
           "note": "fair_hvg2000: all methods see the same 2000 HVG features, "
                   "but TabFM's in-context forward is capped to "
                   f"{TABFM_MAX_ROWS} context rows x {TABFM_MAX_FEATURES} features "
                   "per member to fit 24GB unified memory (the full HVG-2000 "
                   "context needs a ~13GB Metal buffer and aborts), while "
                   "DeepMapper and XGBoost train on all context cells x 2000 "
                   "features. deepmapper_native_full: linear/cnn_small and XGBoost "
                   "on ~33k unfiltered genes (DeepMapper's thesis regime); XGBoost "
                   "can enter it because trees are ~linear in features, but TabFM "
                   "is impractical there (O(features^2) feature attention). XGBoost "
                   "is the classical no-filter tabular baseline; its gain "
                   "importances are a tree-based analogue of DeepMapper attribution."}
    json.dump(res, open(f"{OUT}/tabfm_headtohead.json", "w"), indent=2)
    log("\nFAIR (HVG-2000):  " + json.dumps(fair))
    log("NATIVE (full):    " + json.dumps(native))
    log(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
