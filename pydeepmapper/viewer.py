"""DeepViewer: look at the pseudo-images and read the genes back off them.

DeepMapper turns each sample into a small image, one feature per pixel, and
then reasons about images. This module lets a person do the same thing: play
the classes side by side, see which pixels move, and hover a moving pixel to
get its gene name back.

What it shows, and what each view is honest about:

  mean image per class     what a typical sample of each class looks like
  difference map           mean(class 1) - mean(class 0), per pixel
  discrimination map       per-pixel univariate AUC, i.e. how well that one
                           gene separates the classes on its own
  frames                   individual samples, played in sequence, so a pixel
                           that flickers is a gene that varies cell to cell
                           rather than one that shifted between classes
  pair difference          the two samples currently on screen, subtracted.
                           Genes that agree go black; brightness is the size
                           of the disagreement and the colour says which side
                           is higher. Animating it is the point: a pixel that
                           stays lit across many random pairings is a real
                           between-class difference, while one that flickers
                           is cell-to-cell variation or dropout. The mean
                           difference map is the same quantity averaged over
                           every sample, so the two should agree where the
                           signal is real.

The dimming control is the point of the thing: below a threshold on |delta|,
pixels are pushed dark, so the ones that move stand out of a field of noise.

ON THE 2D-VERSUS-1D QUESTION, because it is easy to get backwards. The pixel
values are per-gene numbers. Where they are drawn changes nothing about them,
so the difference map, the discrimination map and every statistic are
IDENTICAL under every layout. Four are offered: the arrangement the model
saw, plain gene order, sorted by per-gene AUC, and sorted by mean difference.
The sorted ones put the strongest genes in one corner, which no random
arrangement can show, and make the gradient from up-regulated to
down-regulated legible at a glance.

What the layout DOES change is what a convolutional model can learn, because
convolution mixes each pixel with its spatial neighbours, and under a random
arrangement those neighbours are unrelated genes. That is why this package
runs several arrangements and accumulates. The measured consequence, from the
backbone comparison, is that the score barely moves while the attributed gene
list does. So: layout is irrelevant to what the data says, and relevant to
what an image model attributes.

Usage:

    from pydeepmapper.viewer import build
    build(X, y, feature_names=genes, out_html="deepviewer.html")

Writes one self-contained HTML file: no server, no network, no dependencies
at view time.
"""
from __future__ import annotations

import base64
import json
import logging
import math
from typing import Optional, Sequence

import numpy as np

log = logging.getLogger("pydeepmapper.viewer")


def _auc_per_feature(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Univariate AUC per column: P(a class-1 sample exceeds a class-0 sample),
    with ties counted as half.

    Ties are the whole difficulty here and getting them wrong is not subtle. In
    sparse expression data most of a column is zeros, so if tied values are
    ranked by row order, and the rows arrive with the classes in blocks, every
    zero in class 1 outranks every zero in class 0 and the AUC goes to 1.0 for
    almost every gene. That is what a stable argsort does, and it produced
    exactly that: 62,600 of 62,710 genes above 0.99 on a contrast whose deltas
    were unremarkable. Average ranks fix it and make the result independent of
    row order, which is the property it should have had all along.
    """
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.full(X.shape[1], 0.5)
    n = X.shape[0]
    idx = np.arange(n)[:, None]
    out = np.empty(X.shape[1])
    for lo in range(0, X.shape[1], 2000):
        blk = X[:, lo:lo + 2000]
        order = np.argsort(blk, axis=0, kind="stable")
        s = np.take_along_axis(blk, order, axis=0)
        # A tie group runs from `first` to `last` in the sorted column, and its
        # average 1-based rank is the midpoint of that span.
        new = np.empty(s.shape, dtype=bool)
        new[0] = True
        new[1:] = s[1:] != s[:-1]
        first = np.maximum.accumulate(np.where(new, idx, 0), axis=0)
        endg = np.empty_like(new)
        endg[:-1] = new[1:]
        endg[-1] = True
        last = np.minimum.accumulate(np.where(endg, idx, n - 1)[::-1], axis=0)[::-1]
        avg = (first + last) / 2.0 + 1.0
        ranks = np.empty(s.shape, dtype=np.float64)
        np.put_along_axis(ranks, order, avg, axis=0)
        u = ranks[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2.0
        out[lo:lo + 2000] = u / (n1 * n0)
    return out


def _llm_template() -> dict:
    """The gene-set prompt framing, taken from bioask if it is installed.

    The viewer is a static file and cannot run Python, so it assembles the
    prompt in JavaScript. The WORDING still comes from bioask, carried in the
    payload, so the two cannot drift: if the library tightens its caution about
    co-selection, a rebuilt viewer inherits it.
    """
    try:
        from bioask.prompts import _SET_SYSTEM          # noqa: WPS437
        from bioask.links import gene_set_links
        return {"available": True, "system": _SET_SYSTEM,
                "set_links": [{"label": l["label"], "url": l["url"]}
                              for l in gene_set_links([])],
                "gene_link": "https://www.genecards.org/cgi-bin/carddisp.pl?gene=",
                "ask": ("Write a concise markdown answer with these sections:\n"
                        "1. **What these genes have in common** - shared pathways, "
                        "complexes or programs, naming which genes support each claim.\n"
                        "2. **Fit with the stated contrast** - is this what the "
                        "condition would be expected to produce, and which genes do "
                        "NOT fit?\n"
                        "3. **Technical caveats** - which members look like expression "
                        "or assay artefacts rather than mechanism.\n"
                        "4. **What is not established** - what would have to be "
                        "measured to turn this from a correlation into a mechanism.")}
    except Exception:
        return {"available": False}


def _q8(a: np.ndarray, lo: float, hi: float) -> bytes:
    """Quantise to uint8 over a fixed range, so frames share one scale."""
    if hi <= lo:
        hi = lo + 1e-9
    v = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    return (v * 255.0).astype(np.uint8).tobytes()


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def build(X, y, feature_names: Optional[Sequence[str]] = None,
          perm: Optional[Sequence[int]] = None,
          out_html: str = "deepviewer.html",
          class_names: Sequence[str] = ("class 0", "class 1"),
          n_frames: int = 24, title: str = "DeepViewer",
          seed: int = 0, payload_json: Optional[str] = None,
          pair_by: str = "none",
          annotations: Optional[dict] = None,
          gene_classes: Optional[dict] = None) -> str:
    """Write a self-contained DeepViewer HTML.

    X            samples x features, dense or sparse (converted per block)
    y            binary labels
    perm         feature -> pixel arrangement. Default is row-major identity,
                 which is the honest default: any other arrangement is a
                 choice the caller should make explicitly, and the viewer
                 records which one was used.
    n_frames     individual samples per class embedded for the animation,
                 sampled across the confidence range so the viewer's
                 top-x%-confidence filter has a spread to work with
    gene_classes optional {class_name: [gene names]} offered as filters, e.g.
                 {"non-coding": gencode_lncRNA_symbols}. Filtering rebuilds the
                 grid over only those genes, so each one is drawn larger
    annotations  optional {gene_name: {field: value}} shown when a picked gene
                 is expanded, e.g. Ensembl id and locus from the atlas's own
                 gene_metadata plus a GENCODE probemap
    pair_by      "none" pairs frames by index; "similarity" reorders the
                 second class so each frame sits beside the cell of the other
                 class it most resembles
    payload_json if given, the data is written here instead of being embedded,
                 and the HTML starts empty with a file picker. One viewer can
                 then open any number of datasets.
    """
    # Names and gene classes both come from one HGNC table via bioask, so the
    # caller supplies neither and a gene cannot end up named as one thing and
    # filtered as another. Either argument, if given, wins: a caller with a
    # curated list should not have it silently replaced.
    if feature_names is not None and (annotations is None or gene_classes is None):
        try:
            from bioask import genes as _bg

            syms = list(feature_names)
            if annotations is None:
                annotations = {}
                for s in syms:
                    r = _bg.lookup(s)
                    if not r["name"] and not r["ensembl"]:
                        continue
                    a = {"name": r["name"], "type": r["locus_type"]}
                    if r["ensembl"]:
                        a["ensembl"] = r["ensembl"]
                    if r["resolved_from"]:
                        a["now called"] = r["resolved_from"]
                    annotations[s] = a
            if gene_classes is None:
                c = _bg.classify(syms)
                gene_classes = {k: v for k, v in
                                (("non-coding", c["noncoding"]),
                                 ("protein-coding", c["coding"]),
                                 ("pseudogene", c["pseudogene"]),
                                 ("unnamed", c["unknown"] + c["other"]))
                                if v}
        except Exception:
            # No bioask, or no cached table and no network. The viewer is
            # usable without names, so this must not stop it being built.
            log.warning("bioask gene table unavailable: no names, no filters",
                        exc_info=True)

    if hasattr(X, "todense"):
        X = np.asarray(X.todense(), dtype=np.float32)
    else:
        X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    n, p = X.shape
    side = int(math.ceil(math.sqrt(p)))
    if perm is None:
        perm = np.arange(p)
    perm = np.asarray(perm, dtype=np.int64)
    if perm.shape[0] != p:
        raise ValueError(f"perm has {perm.shape[0]} entries for {p} features")

    ia = np.where(y == 0)[0]
    ib = np.where(y == 1)[0]
    mean_a = X[ia].mean(axis=0)
    mean_b = X[ib].mean(axis=0)
    delta = mean_b - mean_a
    auc = _auc_per_feature(X, y)

    # Per-sample confidence along the class-difference direction: project each
    # sample onto the (standardised) delta vector. This is the chord score, so
    # "most confident" means "expresses the between-class difference most
    # strongly". numpy only, so the module keeps its single dependency.
    sd = X.std(axis=0) + 1e-9
    w = delta / sd
    w = w / (np.linalg.norm(w) + 1e-9)
    proj = (X / sd) @ w
    pa, pb = proj[ia], proj[ib]
    # rank within class, 0 = least like its own class, 1 = most
    conf_a = 1.0 - (np.argsort(np.argsort(pa)) / max(1, len(pa) - 1))
    conf_b = np.argsort(np.argsort(pb)) / max(1, len(pb) - 1)

    rng = np.random.default_rng(seed)
    # Sample across the whole confidence range rather than at random, so the
    # viewer's confidence filter has something to filter. Random sampling
    # would give an unpredictable spread and the top-x% control would be
    # meaningless at small n_frames.
    def spread(idx, conf, k):
        k = min(k, len(idx))
        order = np.argsort(-conf)
        take = np.linspace(0, len(idx) - 1, k).round().astype(int)
        return idx[order[take]], conf[order[take]]

    pick_a, cval_a = spread(ia, conf_a, n_frames)
    pick_b, cval_b = spread(ib, conf_b, n_frames)

    pair_dist = None
    if pair_by == "similarity":
        # Reorder the second class so frame i of each class is the pair of
        # cells that most resemble each other ACROSS the classes. What is left
        # lit in the difference pane is then what still separates two cells
        # that are otherwise in similar states, which is a stronger thing to
        # look at than a random pairing.
        #
        # Distance is computed on the most variable genes only: over all
        # 62,710 features, which are mostly zero, every pair of cells looks
        # equally far apart and the matching is meaningless.
        var = X.var(axis=0)
        top = np.argsort(-var)[:2000]
        A = X[np.ix_(pick_a, top)].astype(np.float64)
        B = X[np.ix_(pick_b, top)].astype(np.float64)
        A = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-9)
        B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-9)
        cost = 1.0 - (A @ B.T) / A.shape[1]          # correlation distance
        try:
            from scipy.optimize import linear_sum_assignment
            _r, col = linear_sum_assignment(cost)     # optimal one-to-one
            how = "optimal (Hungarian)"
        except Exception:
            col, used = [], set()                     # greedy fallback
            for i in range(cost.shape[0]):
                order = np.argsort(cost[i])
                j = next((int(x) for x in order if int(x) not in used), int(order[0]))
                used.add(j); col.append(j)
            col = np.array(col); how = "greedy"
        pair_dist = [round(float(cost[i, col[i]]), 4) for i in range(len(col))]
        pick_b = pick_b[col]; cval_b = cval_b[col]

        # A cross-class distance means nothing on its own. The floor is how
        # far apart two cells of the SAME class are, matched the same way. If
        # the two are close, then cell-to-cell variation dominates the class
        # difference and there are no "similar states" to find.
        def _within(idx):
            r2 = np.random.default_rng(seed + 11)
            k = min(len(pick_a), len(idx) // 2)
            g1 = r2.choice(idx, k, replace=False)
            rest = np.setdiff1d(idx, g1)
            g2 = r2.choice(rest, k, replace=False)
            def zs(M):
                M = X[np.ix_(M, top)].astype(np.float64)
                return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
            cc = 1.0 - (zs(g1) @ zs(g2).T) / len(top)
            try:
                from scipy.optimize import linear_sum_assignment as _lsa
                _r, cl = _lsa(cc)
                return float(np.mean([cc[i, cl[i]] for i in range(len(cl))]))
            except Exception:
                return float(np.mean(cc.min(axis=1)))

        floor_a, floor_b = _within(ia), _within(ib)
        payload_pairing = {"mode": "similarity", "method": how,
                           "genes_used": int(len(top)),
                           "distance_per_pair": pair_dist,
                           "mean_cross_class": round(float(np.mean(pair_dist)), 4),
                           "floor_within_class": [round(floor_a, 4), round(floor_b, 4)],
                           "note": "0 = identical profile, 1 = uncorrelated. Read the "
                                   "cross-class distance against the within-class "
                                   "floor: if they are close, cell-to-cell variation "
                                   "dominates the class difference."}
    else:
        payload_pairing = {"mode": "none",
                           "note": "frames are paired arbitrarily by index"}

    # Each panel gets its OWN robust range. A single global range is what an
    # earlier version used and it rendered almost black: single-cell data is
    # mostly zeros, so a range set by the maximum leaves typical values in the
    # bottom few percent of the scale, and a delta of 0.03 against a range of
    # +-1.9 is invisible. Scale each map by a high percentile of its own
    # magnitude, and clip.
    nz = X[X > 0]
    lo = 0.0
    hi = float(np.percentile(nz, 99.0)) if nz.size else 1.0
    frames_a = [_b64(_q8(X[i], lo, hi)) for i in pick_a]
    frames_b = [_b64(_q8(X[i], lo, hi)) for i in pick_b]

    dmax = float(np.percentile(np.abs(delta), 99.5)) or 1e-9
    amax = float(np.percentile(np.abs(auc - 0.5), 99.5)) or 1e-9
    payload = {
        "title": title,
        "side": side,
        "n_features": int(p),
        "n_samples": int(n),
        "class_names": list(class_names),
        "n_class": [int(len(ia)), int(len(ib))],
        "perm": _b64(perm.astype(np.int32).tobytes()),
        "names": list(feature_names) if feature_names is not None else None,
        "annotations": annotations,
        "gene_classes": {k: sorted(set(v) & set(feature_names or []))
                         for k, v in (gene_classes or {}).items()},
        "mean_a": _b64(_q8(mean_a, lo, float(np.percentile(mean_a, 99.5)) or hi)),
        "mean_b": _b64(_q8(mean_b, lo, float(np.percentile(mean_b, 99.5)) or hi)),
        # The ceiling the two arrays above were quantised over, which is NOT
        # value_range: that one belongs to the frames. Recorded because a
        # reader who dequantises with the wrong ceiling gets a plausible
        # abundance that is off by a constant factor and no error anywhere.
        "mean_range": [lo, float(np.percentile(mean_a, 99.5)) or hi,
                       float(np.percentile(mean_b, 99.5)) or hi],
        "delta": _b64(_q8(delta, -dmax, dmax)),
        "delta_max": dmax,
        # Exact values for the tooltip and the picked list. The uint8 arrays
        # above are for DRAWING only, and are quantised over the 99.5th
        # percentile so the maps are not washed out by a few extremes. That
        # clips the strongest genes to the same byte, which is right for a
        # picture and wrong for a readout: NEAT1, MALAT1 and HSPA8 all read
        # 0.2495 while their true deltas are 1.42, 0.75 and 1.86. Precisely
        # the genes worth clicking on were the ones reading identically.
        "delta_exact": _b64(delta.astype(np.float32).tobytes()),
        "auc_exact": _b64(auc.astype(np.float32).tobytes()),
        "auc": _b64(_q8(np.abs(auc - 0.5), 0.0, amax)),
        "auc_max": amax,
        "frames_a": frames_a,
        "frames_b": frames_b,
        "pairing": payload_pairing,
        "llm": _llm_template(),
        "conf_a": [round(float(v), 4) for v in cval_a],
        "conf_b": [round(float(v), 4) for v in cval_b],
        "value_range": [lo, hi],
    }
    blob = json.dumps(payload)
    if payload_json:
        with open(payload_json, "w") as fh:
            fh.write(blob)
        blob = "null"      # viewer starts empty and loads the file on demand
    html = _HTML.replace("__PAYLOAD__", blob)
    with open(out_html, "w") as fh:
        fh.write(html)
    return out_html


_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>DeepViewer</title>
<style>
 body{margin:0;background:#111;color:#ddd;font:13px/1.45 system-ui,sans-serif}
 header{padding:8px 14px;border-bottom:1px solid #333;display:flex;gap:10px;
        align-items:center;flex-wrap:wrap;row-gap:8px}
 /* The controls were one long flat row that wrapped arbitrarily, so related
    things ended up apart and the eye had nothing to hold on to. They are now
    labelled clusters with a rule between them, and they wrap as blocks. */
 .grp{display:flex;gap:7px;align-items:center;padding:2px 12px 2px 0;
      border-right:1px solid #2c2c2c}
 .grp:last-of-type{border-right:none}
 .grp>.gl{color:#666;font-size:10.5px;text-transform:uppercase;
          letter-spacing:.06em;margin-right:2px}
 header label{display:flex;gap:5px;align-items:center;white-space:nowrap}
 h1{font-size:15px;margin:0;font-weight:600;margin-right:6px}
 /* A grid, not flex-wrap: panes were different heights because their titles
    wrapped to different line counts, which pushed the last pane out of
    alignment and off the bottom. Fixing the title box to two lines makes
    every pane identical, so the grid stays even. */
 .panes{display:grid;gap:10px;padding:10px;
        grid-template-columns:repeat(auto-fill, minmax(316px, 1fr));
        align-items:start}
 .pane{background:#181818;border:1px solid #2c2c2c;border-radius:6px;padding:8px}
 /* Exact pixels: 2.6em against an 11.5px font rounded to just under two
    lines, so the second line was clipped halfway. 15px lines in a 34px box
    fits two with room to spare. */
 .pane h2{font-size:11.5px;margin:0 0 6px;font-weight:600;color:#bbb;
          height:34px;line-height:15px;overflow:hidden;display:-webkit-box;
          -webkit-line-clamp:2;-webkit-box-orient:vertical}
 .pane .hd{display:flex;align-items:flex-start;gap:6px}
 .pane .hd h2{flex:1}
 .addvis{font-size:10px;padding:1px 5px;flex:none;margin-top:1px}
 canvas{display:block;image-rendering:pixelated;cursor:crosshair;background:#000}
 label{display:flex;gap:5px;align-items:center;color:#aaa;white-space:nowrap}
 input[type=range]{width:110px}
 input[type=text]{background:#0c0c0c;border:1px solid #3a3a3a;color:#ddd;
        border-radius:4px;padding:3px 7px;width:130px}
 button{background:#222;color:#ddd;border:1px solid #3a3a3a;border-radius:4px;
        padding:3px 9px;cursor:pointer}
 button:hover{background:#2a2a2a}
 #tip{position:fixed;pointer-events:none;background:#000;border:1px solid #555;
      padding:5px 8px;border-radius:4px;font-size:12px;display:none;z-index:9}
 #picked{padding:0 14px 14px}
 #answer{padding:0 14px 18px;font-size:13px;line-height:1.5;color:#cfcfcf;
         max-width:900px;white-space:pre-wrap}
 #answer .hd{color:#9c9;font-weight:600;margin:10px 0 4px}
 #answer .err{color:#e88}
 #answer table{border-collapse:collapse;font-size:12px;margin-top:6px}
 #answer td{padding:2px 10px 2px 0;vertical-align:top}
 /* One row per gene ran off the bottom of the page as soon as a few dozen
    were picked. A responsive grid keeps them in view without scrolling. */
 #picked .pk{display:grid;gap:2px 10px;
             grid-template-columns:repeat(auto-fill, minmax(230px, 1fr))}
 #picked .pkc{display:flex;gap:6px;align-items:baseline;font-size:12px;
              padding:2px 6px 2px 2px;border-radius:3px}
 #picked .pkc:hover{background:#1b1b1b}
 #picked .num{color:#888;font-variant-numeric:tabular-nums;margin-left:auto}
 #picked .g{color:#9c9;font-weight:600}
 #picked .n{color:#888}
 #picked .ann{color:#7ab;font-size:11.5px}
 #pickbar{padding:0 14px 6px;display:flex;gap:8px;align-items:center}
 code{color:#8bd}
 .note{color:#888;max-width:78ch;padding:0 14px 8px;font-size:12px}
 .hit{color:#ffd479}
</style></head><body>
<header>
  <h1 id="ttl">DeepViewer</h1>

  <span class="grp"><span class="gl">data</span>
    <label>file <input type="file" id="file" accept=".json"></label>
    <span id="pairpick" style="display:none">
      <label><select id="sideA" style="min-width:140px"></select></label>
      <label>vs <select id="sideB" style="min-width:140px"></select></label>
      <span id="pairmsg" style="color:#a77;font-size:11.5px"></span>
    </span>
  </span>

  <span class="grp"><span class="gl">show</span>
    <label>layout <select id="layout">
      <option value="model">model arrangement</option>
      <option value="gene">gene order (1D)</option>
      <option value="auc">sorted by per-gene AUC</option>
      <option value="delta">sorted by mean difference</option>
      <option value="cov0">flicker together (from pane 1)</option>
      <option value="cov1">flicker together (from pane 2)</option>
      <option value="covd">flicker together (from the difference)</option>
    </select></label>
    <label>zoom <input type="range" id="zoom" min="1" max="24" step="0.5" value="1"
           style="width:90px"><span id="zv">1x</span></label>
    <label>find <input type="text" id="find" placeholder="e.g. HSPA8" style="width:110px"></label>
  </span>

  <span class="grp"><span class="gl">filter</span>
    <label>dim below <span id="dimwhat">|&#916;|</span>
      <input type="range" id="thr" min="0" max="100" value="20" style="width:90px">
      <span id="thrv"></span></label>
    <label>top <input type="range" id="conf" min="5" max="100" step="5" value="100"
           style="width:70px"><span id="confv"></span></label>
    <label title="keep only genes whose own AUC separates the classes at least this well, in either direction">
      AUC &#8805; <input type="range" id="aucmin" min="500" max="1000" value="500" step="5"
      style="width:70px"><span id="aucminv">0.50</span></label>
    <label title="ctrl-click or drag to pick several classes; picking all of them is the same as picking none">
      class <select id="filter" multiple size="1" style="height:26px;min-width:120px"></select></label>
  </span>

  <span class="grp"><span class="gl">play</span>
    <button id="play">pause</button>
    <label>speed <input type="range" id="speed" min="60" max="2000" step="20" value="600"
           style="width:80px"><span id="spv"></span></label>
  </span>

  <span class="grp"><span class="gl">export</span>
    <button id="snap" title="save the panes, the settings that produced them and the picked genes, as a PNG">snapshot</button>
    <button id="rec" title="record the panes while the frames play, as a WebM">record</button>
  </span>

  <span class="grp"><span class="gl">reset</span>
    <button id="reset">view</button>
    <button id="clear">picks</button>
    <button id="dm-run" style="display:none" title="send the genes currently shown to DeepMapper">run DeepMapper</button>
  </span>

  <span style="color:#666;font-size:11.5px;flex-basis:100%">drag a box to zoom · shift-drag to pan · wheel to zoom · click a pixel to pick</span>
</header>
<div class="note" id="meta"></div>
<div class="panes" id="panes"></div>
<div id="pickbar" style="display:none">
  <b style="color:#9c9">picked genes</b>
  <button id="pk-all">select all</button>
  <button id="pk-expand">expand</button>
  <button id="pk-del">delete</button>
  <button id="pk-copy">copy list</button>
  <button id="pk-exclude" title="drop these genes from the grid and every filter below">exclude</button>
  <button id="pk-unexclude" style="display:none">restore excluded</button>
  <button id="pk-ask">copy LLM question</button>
  <button id="pk-ask-live" style="display:none">ask</button>
  <button id="pk-interpret" style="display:none"
          title="resolve these genes to names, positions, structural classes and GWAS overlap, then interpret those findings">interpret</button>
  <button id="pk-gwas" style="display:none">GWAS</button>
  <input type="text" id="pk-context" placeholder="contrast, e.g. up in bortezomib vs vehicle"
         style="width:270px">
  <span id="pk-count" style="color:#777"></span>
</div>
<div id="picked"></div>
<div id="answer"></div>
<div id="tip"></div>
<script>
let D = __PAYLOAD__;
const dec = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
let perm, meanA, meanB, delta, auc, framesA, framesB, P, S, inv, names;
let deltaX = null, aucX = null;        // exact values, for readouts only
let view = {scale:1, ox:0, oy:0}, thr=20, confPct=100, layout='model';
// feature -> pixel for each layout, built once and cached. 'model' is the
// arrangement the network saw; the sorted ones put the strongest genes in one
// corner, which no random arrangement can show.
const orders = {};
// Several classes at once, unioned. Every class selected is the same as none
// selected, which is why 'all' is not an option in the list: it would be a
// fifth thing meaning what the other four already mean together.
let filterSet = new Set(), aucMin = 0.5;
// Genes taken out of consideration entirely. This is not dimming: an excluded
// gene leaves the grid, leaves the AUC filter's denominator and leaves the
// picked list. It cannot change the stored per-gene numbers, which were
// computed once over the whole vocabulary, so excluding MALAT1 here does NOT
// refit anything. For a real refit on a smaller vocabulary pass the same names
// to DeepMapperConfig(exclude_features=[...]) and run again. The viewer says
// so on screen rather than letting the two be confused.
let excluded = new Set();
// A layout change moves every gene at once, and a hard cut gives the eye no
// way to follow where anything went. Interpolating the pixel coordinates
// makes the move legible: a block of genes travelling together IS the
// clustering, seen happening. Slow on purpose, because the information is in
// the motion rather than in either endpoint.
let anim = null;              // {from: Int32Array, to: Int32Array, t0, ms, sd}
const MOVE_MS = 2600;
// Minimum per-gene discrimination, as an AUC in [0.5, 1]. A gene qualifies on
// |AUC - 0.5|, so a down-regulated gene at 0.33 counts as 0.67: direction is
// not the question here, separation is. This composes with the class filter
// rather than replacing it, and it rebuilds the grid the same way, which is
// the point. Selecting on 0.5 admits every gene in the vocabulary, and most of
// them are at chance.
// The active set is the genes the filter admits. Filtering does not merely
// hide: the grid is rebuilt over the survivors, so 500 non-coding genes are
// drawn on a 23x23 grid rather than scattered over 251x251, which is the only
// way they are big enough to see.
function aucOf(f){
  // exact where the payload carries it; the quantised map is |AUC-0.5| scaled
  return aucX ? Math.abs(aucX[f] - 0.5) : (auc[f] / 255) * D.auc_max;
}
function filterKey(){ return [...filterSet].sort().join('+') || 'all'; }
function activeList(){
  const k = 'act_' + filterKey() + '_' + aucMin + '_x' + excluded.size;
  if (orders[k]) return orders[k];
  let list;
  const nCls = Object.keys(D.gene_classes || {}).length;
  if (!filterSet.size || filterSet.size === nCls || !names){
    list = Array.from({length:P}, (_,f)=>f);
  } else {
    const want = new Set();
    for (const c of filterSet) for (const g of (D.gene_classes||{})[c]||[]) want.add(g);
    list = [];
    for (let f=0; f<P; f++) if (want.has(names[f])) list.push(f);
    if (!list.length) list = Array.from({length:P}, (_,f)=>f);
  }
  if (excluded.size && names) list = list.filter(f => !excluded.has(names[f]));
  if (aucMin > 0.5){
    const cut = aucMin - 0.5;
    const kept = list.filter(f => aucOf(f) >= cut);
    // An empty grid is worse than an honest one, so refuse to filter to nothing
    // and let the status line report that the threshold was too high.
    list = kept.length ? kept : list.slice(0, 1);
  }
  orders[k] = list;
  return list;
}
function sideFor(){ return Math.max(1, Math.ceil(Math.sqrt(activeList().length))); }
function orderFor(mode){
  const k = mode + '_' + filterKey() + '_' + aucMin;
  if (orders[k]) return orders[k];
  const act = activeList();
  const pos = new Int32Array(P).fill(-1);      // -1 = not in the active set
  if (mode === 'model'){
    // keep the model's relative order, compacted onto the smaller grid
    const byPerm = act.slice().sort((a,b) => perm[a]-perm[b]);
    byPerm.forEach((f,r) => pos[f] = r);
  } else if (mode === 'gene'){
    act.forEach((f,r) => pos[f] = r);
  } else if (mode.startsWith('cov')){
    const which = mode === 'cov1' ? 1 : (mode === 'covd' ? 'd' : 0);
    covOrder(which, act).forEach((f,r) => pos[f] = r);
  } else {
    const key = (mode === 'auc')
      ? (aucX ? f => Math.abs(aucX[f]-0.5) : f => Math.abs(auc[f]-127.5))
      : (deltaX ? f => deltaX[f] : f => delta[f]-127.5);
    act.slice().sort((a,b) => key(b)-key(a)).forEach((f,r) => pos[f] = r);
  }
  orders[k] = pos;
  return pos;
}
function covOrder(which, act){
  // Put genes that flicker together next to each other.
  //
  // Each gene becomes a vector of its values across the frames of one pane.
  // THE VECTOR IS CENTRED AND SCALED PER GENE FIRST, which is the whole point:
  // without it the leading component is overall abundance and the layout
  // collapses into a re-sort by expression level, which the delta layout
  // already gives. Normalised, the component captures the SHAPE of the
  // flicker, so two genes that rise and fall together land together whatever
  // their levels.
  //
  // The covariance is over frames, not genes, so it is 24x24 whatever the
  // vocabulary size, and one power iteration gives the leading direction
  // cheaply. Projecting each gene onto it gives a scalar, and sorting by that
  // scalar puts similar profiles adjacent.
  const A = activeFrames(0), B = activeFrames(1);
  const F = Math.min(A.length, B.length);
  if (!F) return act.slice();
  const val = (i, f) => which === 'd' ? (B[i][f] - A[i][f])
                                      : (which === 1 ? B[i][f] : A[i][f]);
  const n = act.length;
  const V = new Float32Array(n * F);
  for (let r = 0; r < n; r++){
    const f = act[r];
    let m = 0;
    for (let i = 0; i < F; i++) m += val(i, f);
    m /= F;
    let s = 0;
    for (let i = 0; i < F; i++){ const d = val(i, f) - m; V[r*F+i] = d; s += d*d; }
    s = Math.sqrt(s);
    if (s > 1e-9){ for (let i = 0; i < F; i++) V[r*F+i] /= s; }
  }
  const C = new Float64Array(F * F);
  for (let r = 0; r < n; r++)
    for (let i = 0; i < F; i++){
      const vi = V[r*F+i];
      if (vi === 0) continue;
      for (let j = i; j < F; j++) C[i*F+j] += vi * V[r*F+j];
    }
  for (let i = 0; i < F; i++) for (let j = 0; j < i; j++) C[i*F+j] = C[j*F+i];
  let w = new Float64Array(F).fill(1 / Math.sqrt(F));
  for (let it = 0; it < 40; it++){
    const u = new Float64Array(F);
    for (let i = 0; i < F; i++){ let s = 0;
      for (let j = 0; j < F; j++) s += C[i*F+j] * w[j]; u[i] = s; }
    let nn = 0; for (let i = 0; i < F; i++) nn += u[i]*u[i];
    nn = Math.sqrt(nn); if (nn < 1e-12) break;
    for (let i = 0; i < F; i++) u[i] /= nn;
    w = u;
  }
  const score = new Float64Array(n);
  for (let r = 0; r < n; r++){ let s = 0;
    for (let i = 0; i < F; i++) s += V[r*F+i] * w[i]; score[r] = s; }
  const idx = Array.from({length:n}, (_,r)=>r).sort((a,b)=>score[a]-score[b]);
  // Serpentine fill, so the last gene of a row sits above the first of the
  // next. A plain row-major fill would break the chain at every row end.
  const sd = sideFor(), out = new Array(n);
  for (let r = 0; r < n; r++){
    const row = Math.floor(r / sd), col = r % sd;
    out[(row % 2 ? sd - 1 - col : col) + row * sd] = act[idx[r]];
  }
  return out.filter(v => v !== undefined);
}
function invFor(mode){
  const k = mode + '_' + filterKey() + '_' + aucMin + '_inv';
  if (orders[k]) return orders[k];
  const pos = orderFor(mode), sd = sideFor(), inv2 = new Int32Array(sd*sd).fill(-1);
  for (let f=0; f<P; f++) if (pos[f] >= 0) inv2[pos[f]] = f;
  orders[k] = inv2;
  return inv2;
}
let frame=0, playing=true, picks=[], hit=-1;   // picks: {name, idx, on}
const VIEW = 300;                      // on-screen size of each pane, in px
const off = {};                        // offscreen S x S canvas per pane
let panesSpec = [];

function load(d){
  D = d;
  perm = new Int32Array(dec(D.perm).buffer);
  deltaX = D.delta_exact ? new Float32Array(dec(D.delta_exact).buffer) : null;
  aucX   = D.auc_exact   ? new Float32Array(dec(D.auc_exact).buffer)   : null;
  if (!deltaX) console.warn('DeepViewer: this payload predates the exact value '
    + 'arrays. Readouts are quantised, so the strongest genes all show the same '
    + 'clipped number. Rebuild the payload from the matrix.');
  meanA = dec(D.mean_a); meanB = dec(D.mean_b);
  delta = dec(D.delta);  auc = dec(D.auc);
  framesA = D.frames_a.map(dec); framesB = D.frames_b.map(dec);
  P = D.n_features; S = D.side; names = D.names;
  inv = new Int32Array(S*S).fill(-1);
  for (let f=0; f<P; f++) inv[perm[f]] = f;
  for (const k in orders) delete orders[k];   // cached orderings are per-dataset
  document.getElementById('ttl').textContent = D.title;
  const pr = D.pairing || {mode:'none'};
  document.getElementById('meta').textContent =
    P.toLocaleString()+' features · '+S+'×'+S+' grid · '+D.n_samples.toLocaleString()+
    ' samples ('+D.n_class[0]+' / '+D.n_class[1]+') · '+framesA.length+' frames per class'+
    ' · pairing: '+(pr.mode==='similarity'
      ? 'most similar cross-class cells ('+pr.method+'), mean distance '+
        pr.mean_cross_class+' against a within-class floor of '+
        pr.floor_within_class.map(v=>v.toFixed(3)).join(' / ')
      : 'by index (arbitrary)');
  panesSpec = [
    {id:'a',  title:D.class_names[0]+' (samples, animating)', kind:'frames', which:'a'},
    {id:'b',  title:D.class_names[1]+' (samples, animating)', kind:'frames', which:'b'},
    {id:'p',  title:'difference between these two samples (brightness = amount)', kind:'pairdiff', live:true},
    {id:'d',  title:'difference  mean('+D.class_names[1]+') − mean('+D.class_names[0]+')', kind:'delta'},
    {id:'u',  title:'per-gene AUC (individual discrimination)', kind:'auc'},
  ];
  const fsel = document.getElementById('filter');
  fsel.innerHTML = Object.keys(D.gene_classes || {}).map(k =>
      '<option value="'+k+'">'+k+' ('+(D.gene_classes[k]||[]).length+')</option>').join('');
  fsel.size = Math.min(5, Math.max(2, fsel.options.length));
  fsel.style.height = '';
  filterSet.clear();
  buildPanes(); view={scale:1,ox:0,oy:0}; render();
}

function buildPanes(){
  const host = document.getElementById('panes'); host.innerHTML='';
  for (const spec of panesSpec){
    const d = document.createElement('div'); d.className='pane';
    d.innerHTML = '<div class="hd"><h2>'+spec.title+'</h2>' +
                  '<button class="addvis" title="add every gene visible and '+
                  'above the dim threshold in this pane">+ visible</button></div>';
    d.querySelector('.addvis').addEventListener('click', () => addVisible());
    const c = document.createElement('canvas');
    c.width = VIEW; c.height = VIEW;
    d.appendChild(c); host.appendChild(d);
    const o = document.createElement('canvas'); o.width=S; o.height=S;
    off[spec.id] = {vis:c, ctx:c.getContext('2d'), o:o, octx:o.getContext('2d'), spec};
    c.addEventListener('mousemove', e => hover(e, spec.id));
    c.addEventListener('mouseleave', () => tip.style.display='none');
    c.addEventListener('click', e => pick(e, spec.id));
    c.addEventListener('wheel', e => { e.preventDefault(); zoomAt(e, spec.id); }, {passive:false});
    c.addEventListener('mousedown', e => startPan(e, spec.id));
  }
}
const tip = document.getElementById('tip');

// which frames pass the confidence filter
function activeFrames(which){
  const conf = which==='a' ? (D.conf_a||[]) : (D.conf_b||[]);
  const fr   = which==='a' ? framesA : framesB;
  if (!conf.length) return fr;
  const cut = 1 - confPct/100;
  const keep = [];
  for (let i=0;i<fr.length;i++) if (conf[i] >= cut) keep.push(fr[i]);
  return keep.length ? keep : fr;
}
function easeInOut(u){ return u < 0.5 ? 2*u*u : 1 - Math.pow(-2*u + 2, 2)/2; }
function livePos(){
  // Pixel index per gene right now: the destination normally, an interpolated
  // position mid-move. Collisions are possible in flight and the last write
  // wins, which is what a crossfade looks like and is not worth resolving.
  const dest = orderFor(layout);
  if (!anim) return dest;
  const el = performance.now() - anim.t0;
  // Self-healing: requestAnimationFrame is throttled or paused in a
  // backgrounded tab, so the driving loop can simply stop and leave the view
  // frozen mid-flight. Expiring on the clock here means the layout is correct
  // the next time anything repaints, whatever happened to the loop.
  if (el >= anim.ms){ anim = null; return dest; }
  const u = easeInOut(el / anim.ms);
  const sd = anim.sd, out = new Int32Array(P).fill(-1);
  for (let f = 0; f < P; f++){
    const a0 = anim.from[f], a1 = anim.to[f];
    if (a1 < 0){ continue; }
    if (a0 < 0){ out[f] = a1; continue; }        // arriving: no origin to leave
    const x0 = a0 % sd, y0 = (a0 / sd) | 0;
    const x1 = a1 % sd, y1 = (a1 / sd) | 0;
    const x = Math.round(x0 + (x1 - x0) * u), y = Math.round(y0 + (y1 - y0) * u);
    out[f] = y * sd + x;
  }
  return out;
}
function startMove(nextLayout){   // render() repaints; the loop only drives time
  const sd = sideFor();
  const from = orderFor(layout).slice();
  layout = nextLayout;
  const to = orderFor(layout);
  if (sideFor() !== sd){ anim = null; return; }   // grid resized: nothing to fly
  anim = {from, to, t0: performance.now(), ms: MOVE_MS, sd};
  (function step(){
    if (!anim) return;
    render();
    if (performance.now() - anim.t0 >= anim.ms){ anim = null; render(); return; }
    requestAnimationFrame(step);
  })();
}
function paint(){                                     // redraw offscreen images
  const ord = livePos();
  const act = activeList(), sd = sideFor();
  // The dim threshold uses the same quantity the layout sorts by, so in a
  // sorted view the surviving pixels are one contiguous block rather than
  // scattered. Sorting by AUC while dimming by delta put bright pixels all
  // over an AUC-sorted grid, which made the sort useless.
  const byAuc = (layout === 'auc');
  const metric = byAuc
    ? f => Math.abs(auc[f]) / 255                 // |AUC - 0.5|, already folded
    : f => Math.abs(delta[f] - 127.5) / 127.5;
  const cut = thr / 100;
  const G = x => Math.pow(Math.max(0,Math.min(1,x)), 0.45);
  for (const k in off){
    const {octx, spec} = off[k];
    if (off[k].o.width !== sd){ off[k].o.width = off[k].o.height = sd; }
    const img = octx.createImageData(sd, sd);
    let src, isDiff = false;
    if (spec.kind==='frames'){
      const fr = activeFrames(spec.which); src = fr[frame % fr.length];
    } else if (spec.kind==='pairdiff'){
      // The two samples on screen right now, subtracted. Genes that agree go
      // black; brightness is how far apart they are, and the colour says
      // which side is higher. Watching it animate shows which pixels stay lit
      // across many random pairings, which is the between-class signal, and
      // which flicker, which is cell-to-cell variation and dropout.
      const fa = activeFrames('a'), fb = activeFrames('b');
      const ca = fa[frame % fa.length], cb = fb[frame % fb.length];
      if (!spec.buf || spec.buf.length !== P) spec.buf = new Int16Array(P);
      for (let i=0;i<P;i++) spec.buf[i] = cb[i] - ca[i];
      src = spec.buf; isDiff = true;
    } else src = spec.kind==='delta' ? delta : auc;
    for (const f of act){
      const px = ord[f];
      if (px < 0) continue;
      // The dim control applies to the pair-difference pane too. It was
      // exempted when that pane showed within-class change, where a
      // between-class threshold was meaningless. Now the pane IS a
      // between-class difference, and dimming is the point: keep only genes
      // that differ consistently, then watch how many of them actually
      // differ in any single pair of cells.
      const dim = metric(f) >= cut ? 1.0 : 0.10;
      const v = src[f]; let r,g,b;
      if (spec.kind==='delta'){
        const t = (v-127.5)/127.5, m = 255*G(Math.abs(t));
        r = t>0?m:0; g = 0.25*m; b = t<0?m:0;
      } else if (spec.kind==='auc'){
        const m = 255*G(v/255); r=m; g=0.78*m; b=0.24*m;
      } else if (isDiff){
        // signed: same red/blue convention as the mean difference pane below,
        // brightness proportional to how far apart the two samples are
        const m = 255*G(Math.min(1, Math.abs(v)/60));
        r = v>0 ? m : 0; g = 0.25*m; b = v<0 ? m : 0;
      } else { r=g=b=255*G(v/255); }
      const o = px*4;
      img.data[o]=r*dim; img.data[o+1]=g*dim; img.data[o+2]=b*dim; img.data[o+3]=255;
    }
    if (hit >= 0 && ord[hit] >= 0){                    // mark the searched gene
      const o = ord[hit]*4;
      img.data[o]=255; img.data[o+1]=220; img.data[o+2]=80; img.data[o+3]=255;
    }
    octx.putImageData(img, 0, 0);
  }
}
function render(){
  paint();
  for (const k in off){
    const {ctx, o} = off[k];
    if (off[k].spec.live){
      const pr = D.pairing || {};
      const d = pr.distance_per_pair;
      const lbl = off[k].vis.parentNode.querySelector('h2');
      lbl.textContent = 'difference between these two samples (brightness = amount)' +
        (d ? '  ·  pair distance ' + d[frame % d.length].toFixed(3) : '');
    }
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = '#000'; ctx.fillRect(0,0,VIEW,VIEW);
    const sz = VIEW * view.scale;
    ctx.drawImage(o, view.ox, view.oy, sz, sz);
    if (band.on && band.id === k){
      const x = Math.min(band.x0,band.x1), y = Math.min(band.y0,band.y1);
      const w = Math.abs(band.x1-band.x0), h = Math.abs(band.y1-band.y0);
      ctx.strokeStyle = '#ffd479'; ctx.lineWidth = 1;
      ctx.setLineDash([4,3]); ctx.strokeRect(x+0.5, y+0.5, w, h);
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(255,212,121,0.10)'; ctx.fillRect(x, y, w, h);
    }
  }
}
function toFeature(e, id){
  const r = off[id].vis.getBoundingClientRect();
  const x = (e.clientX-r.left) * (VIEW/r.width);
  const y = (e.clientY-r.top)  * (VIEW/r.height);
  const sd = sideFor(), sz = VIEW*view.scale;
  const gx = Math.floor((x - view.ox)/sz * sd);
  const gy = Math.floor((y - view.oy)/sz * sd);
  if (gx<0||gy<0||gx>=sd||gy>=sd) return -1;
  const px = gy*sd+gx;
  return px < sd*sd ? invFor(layout)[px] : -1;
}
function hover(e, id){
  if (panning) return;
  const f = toFeature(e, id);
  if (f<0 || f>=P){ tip.style.display='none'; return; }
  const nm = names ? names[f] : ('feature '+f);
  // Without the exact arrays every strong gene reads as the same clipped
  // number, so the readout is marked approximate rather than printed as if
  // it were measured. A payload built before those arrays existed is the
  // only way to get here; rebuild it and the mark goes away.
  const dv = deltaX ? deltaX[f].toFixed(4) : ('~' + ((delta[f]-127.5)/127.5*D.delta_max).toFixed(2));
  const av = aucX   ? aucX[f].toFixed(3)   : ('~' + (0.5 + auc[f]/255*D.auc_max).toFixed(2));
  const dimmed = isDim(f);
  tip.innerHTML = '<b>'+nm+'</b><br>&#916; '+dv+'<br>AUC '+av +
    (deltaX ? '' : '<br><i>approximate: payload has no exact values, rebuild it</i>') +
    (dimmed ? '<br><i>dimmed: below the threshold, not selectable</i>' : '');
  tip.style.color = dimmed ? '#777' : '#ddd';
  tip.style.borderColor = dimmed ? '#333' : '#555';
  off[id].vis.style.cursor = dimmed ? 'not-allowed' : 'crosshair';
  tip.style.left=(e.clientX+14)+'px'; tip.style.top=(e.clientY+14)+'px';
  tip.style.display='block';
}
function isDim(f){
  const cut = thr/100;
  const m = (layout === 'auc') ? Math.abs(auc[f])/255
                               : Math.abs(delta[f]-127.5)/127.5;
  return m < cut;
}
function pick(e, id){
  if (moved) return;
  const f = toFeature(e, id);
  if (f<0||f>=P) return;
  // A dimmed pixel is one the current threshold has ruled out. Adding it on a
  // stray click would quietly contaminate a selection, so it is refused and
  // the tooltip says why.
  if (isDim(f)) return;
  const nm = names ? names[f] : ('feature '+f);
  if (!picks.some(p => p.name === nm)) picks.push({name:nm, idx:f, on:false});
  drawPicks();
}
function addVisible(cap = 400){
  // Genes inside the current viewport AND above the dim threshold. Both
  // conditions matter: without the viewport test, zooming would be pointless;
  // without the threshold test, one click at 1x would add all 62,710.
  const ord = orderFor(layout);
  const act = activeList(), sd = sideFor();
  const byAuc = (layout === 'auc');
  const metric = byAuc ? f => Math.abs(auc[f])/255
                       : f => Math.abs(delta[f]-127.5)/127.5;
  const cut = thr/100, sz = VIEW*view.scale;
  const x0 = Math.max(0, Math.floor((-view.ox)/sz*S));
  const x1 = Math.min(S-1, Math.ceil((VIEW-view.ox)/sz*S));
  const y0 = Math.max(0, Math.floor((-view.oy)/sz*S));
  const y1 = Math.min(S-1, Math.ceil((VIEW-view.oy)/sz*S));
  const found = [];
  for (let f=0; f<P; f++){
    if (metric(f) < cut) continue;
    const px = ord[f], gx = px % S, gy = (px / S) | 0;
    if (gx < x0 || gx > x1 || gy < y0 || gy > y1) continue;
    found.push(f);
  }
  found.sort((a,b) => metric(b) - metric(a));     // strongest first
  const room = found.slice(0, cap);
  let added = 0;
  for (const f of room){
    const nm = names ? names[f] : ('feature '+f);
    if (!picks.some(p => p.name === nm)){ picks.push({name:nm, idx:f, on:false}); added++; }
  }
  drawPicks();
  document.getElementById('pk-count').textContent =
    picks.length + ' picked, ' + picks.filter(p=>p.on).length + ' ticked · added ' +
    added + (found.length > cap ? ' (capped at ' + cap + ' of ' + found.length +
    ' visible, strongest kept)' : '');
}
let expanded = false;
function drawPicks(){
  const bar = document.getElementById('pickbar');
  const box = document.getElementById('picked');
  bar.style.display = picks.length ? 'flex' : 'none';
  document.getElementById('pk-count').textContent =
    picks.length + ' picked, ' + picks.filter(p=>p.on).length + ' ticked';
  if (!picks.length){ box.innerHTML=''; return; }
  const ann = D.annotations || {};
  box.innerHTML = '<div class="pk">' + picks.map((p,i) => {
    const dv = deltaX ? deltaX[p.idx].toFixed(4)
                      : ((delta[p.idx]-127.5)/127.5*D.delta_max).toFixed(2);
    const av = aucX ? aucX[p.idx].toFixed(3)
                    : (0.5 + auc[p.idx]/255*D.auc_max).toFixed(2);
    let extra = '';
    if (expanded){
      const a = ann[p.name];
      const bits = a ? Object.keys(a).map(k => k+' '+a[k]) : [];
      bits.unshift('index '+p.idx);
      extra = '<div class="ann">'+bits.join(' · ')+'</div>';
    }
    return '<div class="pkc"><input type="checkbox" data-i="'+i+'"'+(p.on?' checked':'')+'>'+
           '<span class="g">'+p.name+'</span>'+
           '<span class="num">&#916;'+dv+'  AUC '+av+'</span>'+extra+'</div>';
  }).join('') + '</div>';
  box.querySelectorAll('input[type=checkbox]').forEach(cb => {
    cb.addEventListener('change', ev => {
      picks[+ev.target.dataset.i].on = ev.target.checked;
      document.getElementById('pk-count').textContent =
        picks.length + ' picked, ' + picks.filter(p=>p.on).length + ' ticked';
    });
  });
}
document.getElementById('pk-all').addEventListener('click', () => {
  const every = picks.every(p => p.on);
  picks.forEach(p => p.on = !every); drawPicks();
});
document.getElementById('pk-expand').addEventListener('click', e => {
  expanded = !expanded; e.target.textContent = expanded ? 'collapse' : 'expand';
  drawPicks();
});
document.getElementById('pk-del').addEventListener('click', () => {
  const ticked = picks.filter(p => p.on).length;
  picks = picks.filter(p => !p.on);          // delete only what is ticked
  if (!ticked && picks.length) return;       // nothing ticked: do nothing
  drawPicks();
});
// A local bioask server, if one is running, turns the copy-out buttons into
// live ones. Without it nothing changes and the page stays a self-contained
// file: the extra buttons simply never appear.
let SRV = null;
const ans = () => document.getElementById('answer');
function say(html, cls){ ans().innerHTML = cls ? '<div class="'+cls+'">'+html+'</div>' : html; }
function picked(){
  const sel = picks.filter(p => p.on);
  return sel.length ? sel : picks;
}
fetch('/api/health').then(r => r.ok ? r.json() : null).then(h => {
  if (!h || !h.ok) return;
  SRV = h;
  if (h.llm && h.llm.enabled){
    document.getElementById('pk-ask-live').style.display = '';
    document.getElementById('pk-interpret').style.display = '';
  }
  document.getElementById('dm-run').style.display = '';
  const g = document.getElementById('pk-gwas');
  g.style.display = '';
  if (h.gwas.catalog !== 'ready'){
    g.disabled = true; g.title = 'GWAS catalogue is ' + h.gwas.catalog;
    // it warms in the background, so look again rather than failing for good
    const poll = setInterval(() => fetch('/api/health').then(r=>r.json()).then(x => {
      if (x.gwas.catalog === 'ready'){ g.disabled = false; g.title=''; clearInterval(poll); }
    }).catch(()=>clearInterval(poll)), 15000);
  }
}).catch(() => {});

function rows_for(use){
  return use.map(p => ({name: p.name,
    delta: deltaX ? +deltaX[p.idx].toFixed(4) : null,
    auc: aucX ? +aucX[p.idx].toFixed(4) : null}));
}
document.getElementById('pk-ask-live').addEventListener('click', e => {
  const use = picked();
  if (!use.length){ say('pick some genes first'); return; }
  const ctx = document.getElementById('pk-context').value.trim() ||
              (D.title + ' (' + D.class_names[1] + ' vs ' + D.class_names[0] + ')');
  const stats = {};
  rows_for(use).forEach(r => { stats[r.name] = {delta: r.delta, auc: r.auc}; });
  e.target.disabled = true;
  say('<div class="hd">asking about ' + use.length + ' genes</div>' +
      'this takes 20 to 60 seconds.');
  fetch('/api/ask', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({genes: use.map(p=>p.name), context: ctx, stats: stats,
                          max_tokens: 2000})})
   .then(r => r.json()).then(d => {
      e.target.disabled = false;
      if (d.error){ say('the call failed: ' + d.error, 'err'); return; }
      const m = d.meta || {};
      say('<div class="hd">' + (m.model||'') + ', ' + (m.seconds||'?') + 's' +
          (m.truncated ? ', truncated' : '') + '</div>' + d.markdown);
   }).catch(err => { e.target.disabled = false; say('the call failed: '+err, 'err'); });
});
document.getElementById('pk-interpret').addEventListener('click', e => {
  // The longer sibling of "ask". That one sends the symbols and asks what they
  // have in common, which fails on a locus nobody has characterised. This
  // resolves the set first, on the server, and asks the model to interpret
  // what the lookups found. It runs for minutes, so it is a job with stages
  // rather than one request, and the evidence is shown whether or not the
  // model ever answers: the lookups are the durable part.
  const use = picked();
  if (!use.length){ say('pick some genes first'); return; }
  const ctx = document.getElementById('pk-context').value.trim() ||
              (D.title + ' (' + D.class_names[1] + ' vs ' + D.class_names[0] + ')');
  const stats = {};
  rows_for(use).forEach(r => { stats[r.name] = {delta: r.delta, auc: r.auc}; });
  e.target.disabled = true;
  // Send the whole measured vocabulary as the background, not just the
  // selection. Without it the server can only describe which classes the set
  // contains, which is a description of what was selected and says nothing.
  // With it, each class is tested against non-members matched on abundance and
  // biotype, which is the one part of the report selection cannot manufacture.
  // Abundance goes over as the raw 0 to 255 code, undequantised on purpose.
  // The null matches within a tolerance proportional to the value, so a
  // monotone code with a zero at zero gives the same matches as the real
  // number, and there is no scale to get wrong. Dequantising with
  // value_range would be wrong anyway: mean_a is quantised over its own
  // 99.5th percentile, which is a different ceiling.
  let bg = null;
  if (deltaX && meanA && names){
    const n = names.length;
    const dl = new Array(n), mn = new Array(n);
    for (let i = 0; i < n; i++){ dl[i] = deltaX[i]; mn[i] = meanA[i]; }
    bg = {genes: names, delta: dl, mean: mn, mean_is_code: true};
  }
  say('<div class="hd">interpreting ' + use.length + ' genes</div>starting');
  fetch('/api/interpret', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({genes: use.map(p=>p.name), context: ctx, stats: stats,
                          background: bg})})
   .then(r => r.json()).then(d => {
      if (d.error){ e.target.disabled = false; say(d.error, 'err'); return; }
      const t0 = Date.now();
      const poll = setInterval(() => {
        fetch('/api/job/' + d.job).then(r => r.json()).then(j => {
          const el = ((Date.now()-t0)/1000).toFixed(0);
          if (j.state === 'running'){
            say('<div class="hd">interpreting ' + d.n_genes + ' genes, ' + el +
                's</div>' + (j.stage || ''));
            return;
          }
          clearInterval(poll); e.target.disabled = false;
          let h = '<div class="hd">' + d.n_genes + ' genes, ' +
                  (j.seconds || el) + 's</div>';
          if (j.state === 'failed'){ say(h + j.error, 'err'); return; }
          if (j.markdown) h += j.markdown + '\n\n';
          else if (j.error) h += '<div class="err">the model call failed: ' +
                                 j.error + '</div>\n';
          h += '<div class="hd">the findings this rests on</div>' +
               '<pre style="white-space:pre-wrap">' +
               (j.evidence||'').replace(/[&<>]/g, c =>
                 ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])) + '</pre>';
          say(h);
        }).catch(err => { clearInterval(poll); e.target.disabled = false;
                          say('lost the job: ' + err, 'err'); });
      }, 2500);
   }).catch(err => { e.target.disabled = false; say('failed: ' + err, 'err'); });
});
document.getElementById('pk-gwas').addEventListener('click', e => {
  const use = picked();
  if (!use.length){ say('pick some genes first'); return; }
  e.target.disabled = true;
  say('<div class="hd">looking up ' + use.length + ' genes in the GWAS Catalog</div>');
  fetch('/api/gwas', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({genes: use.map(p=>p.name)})})
   .then(r => r.json()).then(d => {
      e.target.disabled = false;
      if (d.error){ say(d.error, 'err'); return; }
      const c = d.controls, t = c.trait_baseline, n = c.density_null;
      let h = '<div class="hd">' + d.n_loci + ' loci, ' +
              d.n_associations.toLocaleString() + ' associations</div>';
      h += '<b>Controls, read these first.</b>\n';
      h += '  trait mix ' + (100*t.fraction_in_set).toFixed(1) + '% of the set vs ' +
           (100*t.fraction_catalogue_wide).toFixed(1) + '% catalogue-wide: ' + t.verdict + '\n';
      h += '  density   ' + n.loci_above_p95 + ' loci above the size-matched p95 of ' +
           n.null_p95 + '/Mb, ' + n.expected_by_chance + ' expected by chance\n';
      h += '  size      r = ' + c.size_confound.pearson_log_span_vs_log_gws_hits +
           ' between log gene-model span and log hit count\n';
      const sk = Object.keys(d.skipped||{});
      if (sk.length) h += '  skipped   ' + sk.map(k=>k+' ('+d.skipped[k]+')').join('; ') + '\n';
      const gw = d.genome_wide || [];
      h += '<div class="hd">genome-wide significant and trait-relevant (' + gw.length +
           '), candidates only</div>';
      h += '<table>' + gw.slice(0,60).map(x =>
        '<tr><td>'+x.locus+'</td><td>'+x.snp+'</td><td>p='+x.p+'</td><td>'+
        x.trait.slice(0,70)+'</td></tr>').join('') + '</table>';
      if (gw.length > 60) h += '\n  (' + (gw.length-60) + ' more, not shown)';
      h += '\n\n' + (d.caveats||[]).map(c => '  NOTE: ' + c).join('\n');
      say(h);
   }).catch(err => { e.target.disabled = false; say('the lookup failed: '+err, 'err'); });
});
document.getElementById('pk-ask').addEventListener('click', () => {
  // Build the bioask gene-set prompt here, from the framing the library put in
  // the payload, and copy it. The viewer is a static file with no server and
  // no key, so it hands you the question rather than making the call: pasting
  // it into any assistant is one step, and no API key is ever in the page.
  const L = D.llm || {};
  const sel = picks.filter(p => p.on);
  const use = sel.length ? sel : picks;
  if (!use.length){ document.getElementById('pk-count').textContent =
    'pick some genes first'; return; }
  if (!L.available){ document.getElementById('pk-count').textContent =
    'bioask is not installed where this file was built, so no framing is embedded';
    return; }
  const ctx = document.getElementById('pk-context').value.trim() ||
              (D.title + ' (' + D.class_names[1] + ' vs ' + D.class_names[0] + ')');
  const rows = use.map(p => {
    const dv = deltaX ? deltaX[p.idx].toFixed(3) : '';
    const av = aucX ? aucX[p.idx].toFixed(3) : '';
    return '- ' + p.name + (dv ? '  delta ' + (dv>0?'+':'') + dv : '') +
           (av ? '  AUC ' + av : '');
  });
  const names_q = encodeURIComponent(use.map(p=>p.name).slice(0,50).join(' '));
  const links = (L.set_links || []).map(l =>
      '- ' + l.label + ': ' + l.url.replace(/identifiers=[^&]*/, 'identifiers='+names_q)
                                   .replace(/\?q=[^&]*/, '?q='+names_q))
    .concat(use.slice(0,12).map(p => '- GeneCards: ' + p.name + ': ' +
      L.gene_link + encodeURIComponent(p.name)));
  const prompt = L.system + '\n\nCONTRAST\n' + ctx + '\n\nGENES (' + use.length +
    ')\n' + rows.join('\n') + '\n\nSOURCES (cite these; do not invent others)\n' +
    links.join('\n') + '\n\n' + L.ask + '\nKeep under ~300 words.';
  navigator.clipboard && navigator.clipboard.writeText(prompt);
  document.getElementById('pk-count').textContent =
    'copied a question about ' + use.length + ' genes (' + prompt.length + ' chars)';
});
document.getElementById('dm-run').addEventListener('click', e => {
  // Send the genes CURRENTLY SHOWN, which is the class selection, the AUC
  // threshold and any exclusions already composed. What you see is what gets
  // analysed, which is the point of doing this from the viewer rather than
  // from a config file.
  const act = activeList();
  if (!act.length){ say('nothing is selected'); return; }
  const genes = names ? act.map(f => names[f]) : act;
  const classes = filterSet.size ? [...filterSet] : ['all'];
  e.target.disabled = true;
  say('<div class="hd">sending ' + genes.length.toLocaleString() + ' genes</div>');
  fetch('/api/deepmapper', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({genes, classes, auc_min: aucMin,
                          excluded: [...excluded], title: D.title})})
   .then(r => r.json()).then(d => {
      e.target.disabled = false;
      if (d.error){ say(d.error, 'err'); return; }
      let h = '<div class="hd">' + d.n_genes.toLocaleString() + ' genes saved</div>';
      h += 'classes: ' + classes.join(' + ') +
           (aucMin > 0.5 ? ', AUC \u2265 ' + aucMin.toFixed(2) : '') +
           (excluded.size ? ', ' + excluded.size + ' excluded' : '') + '\n';
      h += 'written to ' + d.path + '\n\n';
      h += d.launched
        ? 'DeepMapper started, job ' + d.job + '. Poll /api/job/' + d.job + '.'
        : 'No matrix is configured on this server, so nothing was run. Use the '
          + 'list where the data lives:\n\n' + d.howto;
      say(h);
   }).catch(err => { e.target.disabled = false; say('failed: ' + err, 'err'); });
});
document.getElementById('pk-exclude').addEventListener('click', () => {
  const sel = picks.filter(p => p.on);
  const take = sel.length ? sel : picks;
  if (!take.length){ say('tick some genes, or pick some, first'); return; }
  take.forEach(p => excluded.add(p.name));
  picks = picks.filter(p => !excluded.has(p.name));
  for (const k in orders) delete orders[k];       // every cached ordering is stale
  document.getElementById('pk-unexclude').style.display = '';
  drawPicks();
  regrid();
  say('<div class="hd">' + excluded.size + ' gene' + (excluded.size === 1 ? '' : 's') +
      ' excluded</div>They are out of the grid and out of every filter below. ' +
      'The deltas and AUCs shown were computed once over the whole vocabulary, ' +
      'so this does not refit anything: to refit without them, pass the same ' +
      'names to DeepMapperConfig(exclude_features=[...]).\n\n  ' +
      [...excluded].join(', '));
});
document.getElementById('pk-unexclude').addEventListener('click', e => {
  excluded.clear();
  for (const k in orders) delete orders[k];
  e.target.style.display = 'none';
  regrid();
  say('');
});
document.getElementById('pk-copy').addEventListener('click', () => {
  const sel = picks.filter(p=>p.on);
  const list = (sel.length ? sel : picks).map(p=>p.name).join(', ');
  navigator.clipboard && navigator.clipboard.writeText(list);
  document.getElementById('pk-count').textContent = 'copied ' +
    (sel.length ? sel.length : picks.length) + ' gene names';
});
function zoomAt(e, id){
  const r = off[id].vis.getBoundingClientRect();
  const x = (e.clientX-r.left)*(VIEW/r.width), y=(e.clientY-r.top)*(VIEW/r.height);
  const old = view.scale;
  const next = Math.min(24, Math.max(1, old * (e.deltaY<0 ? 1.2 : 1/1.2)));
  view.ox = x - (x-view.ox)*(next/old);
  view.oy = y - (y-view.oy)*(next/old);
  view.scale = next;
  document.getElementById('zoom').value = next;
  document.getElementById('zv').textContent = next.toFixed(1)+'x';
  clamp(); render();
}
// Plain drag draws a box and zooms to it; shift-drag pans. A drag under a few
// pixels is treated as a click, so picking a single gene still works.
let panning=false, moved=false, px0=0, py0=0;
let band = {on:false, id:null, x0:0, y0:0, x1:0, y1:0};

function canvasXY(e, id){
  const r = off[id].vis.getBoundingClientRect();
  return [(e.clientX-r.left)*(VIEW/r.width), (e.clientY-r.top)*(VIEW/r.height)];
}
function startPan(e, id){
  moved = false;
  if (e.shiftKey){ panning=true; px0=e.clientX; py0=e.clientY; return; }
  const [x,y] = canvasXY(e, id);
  band = {on:true, id:id, x0:x, y0:y, x1:x, y1:y};
}
window.addEventListener('mousemove', e => {
  if (panning){
    const dx=e.clientX-px0, dy=e.clientY-py0;
    if (Math.abs(dx)+Math.abs(dy) > 3) moved=true;
    view.ox += dx; view.oy += dy; px0=e.clientX; py0=e.clientY;
    clamp(); render(); return;
  }
  if (band.on){
    const [x,y] = canvasXY(e, band.id);
    band.x1 = x; band.y1 = y;
    if (Math.abs(band.x1-band.x0) + Math.abs(band.y1-band.y0) > 3) moved = true;
    render();
  }
});
window.addEventListener('mouseup', () => {
  if (band.on){
    const w = Math.abs(band.x1-band.x0), h = Math.abs(band.y1-band.y0);
    if (w > 4 && h > 4) zoomToBand();
    band.on = false; render();
  }
  panning = false;
  setTimeout(()=>moved=false, 30);
});
function zoomToBand(){
  // box corners -> fraction of the whole image, then fit that fraction
  const sz = VIEW*view.scale;
  const u0 = (Math.min(band.x0,band.x1) - view.ox)/sz;
  const v0 = (Math.min(band.y0,band.y1) - view.oy)/sz;
  const u1 = (Math.max(band.x0,band.x1) - view.ox)/sz;
  const v1 = (Math.max(band.y0,band.y1) - view.oy)/sz;
  const span = Math.max(u1-u0, v1-v0, 1/ S);      // never past one gene per pane
  const next = Math.min(24, Math.max(1, 1/span));
  view.scale = next;
  view.ox = -u0 * VIEW * next;
  view.oy = -v0 * VIEW * next;
  clamp();
  document.getElementById('zoom').value = next;
  document.getElementById('zv').textContent = next.toFixed(1)+'x';
}
function clamp(){
  const sz = VIEW*view.scale;
  view.ox = Math.min(0, Math.max(VIEW-sz, view.ox));
  view.oy = Math.min(0, Math.max(VIEW-sz, view.oy));
}
function centreOn(f){
  const px = orderFor(layout)[f];
  if (px < 0) return;                       // filtered out of the active set
  const sd = sideFor();
  const gx = px % sd, gy = Math.floor(px / sd);
  const sz = VIEW*view.scale;
  view.ox = VIEW/2 - (gx+0.5)/sd*sz;
  view.oy = VIEW/2 - (gy+0.5)/sd*sz;
  clamp(); render();
}
document.getElementById('find').addEventListener('input', e => {
  const q = e.target.value.trim().toUpperCase();
  hit = -1;
  if (q && names){
    let i = names.findIndex(n => n.toUpperCase() === q);
    if (i < 0) i = names.findIndex(n => n.toUpperCase().startsWith(q));
    hit = i;
  }
  if (hit >= 0){
    if (view.scale < 8){ view.scale = 8; document.getElementById('zoom').value = 8;
                         document.getElementById('zv').textContent = '8.0x'; }
    centreOn(hit);
    e.target.style.color = '#ffd479';
  } else { e.target.style.color = q ? '#e77' : '#ddd'; render(); }
});
document.getElementById('zoom').addEventListener('input', e => {
  const next = +e.target.value, old = view.scale;
  view.ox = VIEW/2 - (VIEW/2-view.ox)*(next/old);
  view.oy = VIEW/2 - (VIEW/2-view.oy)*(next/old);
  view.scale = next;
  document.getElementById('zv').textContent = next.toFixed(1)+'x';
  clamp(); render();
});
document.getElementById('thr').addEventListener('input', e => {
  thr=+e.target.value; document.getElementById('thrv').textContent=thr+'%'; render(); });
document.getElementById('conf').addEventListener('input', e => {
  confPct=+e.target.value; document.getElementById('confv').textContent=confPct+'%'; render(); });
document.getElementById('filter').addEventListener('change', e => {
  filterSet = new Set([...e.target.selectedOptions].map(o => o.value));
  regrid();
});
function regrid(){
  view = {scale:1, ox:0, oy:0};             // the grid changed size
  document.getElementById('zoom').value = 1;
  document.getElementById('zv').textContent = '1x';
  const n = activeList().length;
  document.getElementById('meta').textContent =
    n.toLocaleString() + ' genes shown on a ' + sideFor() + '×' + sideFor() +
    ' grid · ' + D.n_samples.toLocaleString() + ' samples' +
    (aucMin > 0.5 ? ' · AUC \u2265 ' + aucMin.toFixed(2) +
       ' keeps ' + n.toLocaleString() + ' of ' + P.toLocaleString() : '') +
    (excluded.size ? ' \u00b7 ' + excluded.size + ' excluded' : '') +
    (filterSet.size && filterSet.size !== Object.keys(D.gene_classes||{}).length
       ? ' \u00b7 ' + [...filterSet].join(' + ') : '');
  render();
}
document.getElementById('aucmin').addEventListener('input', e => {
  aucMin = (+e.target.value) / 1000;
  document.getElementById('aucminv').textContent = aucMin.toFixed(2);
  regrid();
});
document.getElementById('layout').addEventListener('change', e => {
  document.getElementById('dimwhat').innerHTML =
    e.target.value === 'auc' ? '|AUC&minus;0.5|' : '|&#916;|';
  const src = document.getElementById('meta');
  if (e.target.value.startsWith('cov'))
    src.textContent = 'computing the flicker layout over ' +
      activeList().length.toLocaleString() + ' genes ...';
  // yield once so the message paints before the ordering blocks the thread
  setTimeout(() => { startMove(e.target.value); regrid(); }, 0);
});
document.getElementById('play').addEventListener('click', e => {
  playing=!playing; e.target.textContent = playing?'pause':'play'; });
document.getElementById('reset').addEventListener('click', () => {
  view={scale:1,ox:0,oy:0}; document.getElementById('zoom').value=1;
  document.getElementById('zv').textContent='1x';
  hit = -1;
  const f = document.getElementById('find');
  f.value = ''; f.style.color = '#ddd';
  render();
});
document.getElementById('clear').addEventListener('click', () => {
  // Clear EVERYTHING selection-related and repaint. Previously this emptied
  // the picks list but left the searched-gene marker painted into the
  // offscreen buffers and never called render(), so the highlight survived
  // until the next search or animation tick redrew over it.
  picks.length = 0;
  drawPicks();
  hit = -1;
  const f = document.getElementById('find');
  f.value = ''; f.style.color = '#ddd';
  render();
});
document.getElementById('file').addEventListener('change', e => {
  const f = e.target.files[0]; if (!f) return;
  const rd = new FileReader();
  rd.onload = () => { try { load(JSON.parse(rd.result)); }
                      catch(err){ alert('could not read payload: '+err); } };
  rd.readAsText(f);
});
document.getElementById('thrv').textContent = thr+'%';
document.getElementById('confv').textContent = confPct+'%';
if (D) load(D); else document.getElementById('meta').textContent =
  'No data embedded. Choose a payload .json with the file control above.';
// ---- contrast picking ------------------------------------------------------
// The payloads for one cell line share an arrangement, so a pixel is the same
// gene in every one and flipping between them is meaningful. This turns that
// into two dropdowns: choose what goes on each side.
//
// Only pairs that were actually built can be shown. A difference between two
// arbitrary conditions could be computed here from their means, but the
// univariate AUC could not, because that needs every cell and the payload
// carries a sample of frames. Offering a pair whose AUC pane would be wrong is
// worse than saying the pair does not exist, so unbuilt pairs are refused by
// name.
let INDEX = null;
function flipPayload(d){
  // Orientation is a presentation choice, not a fact about the data. delta is
  // stored centred on 127.5 so it mirrors; auc_exact becomes 1 - auc; the
  // display auc is |auc - 0.5|, already folded, so it does not change.
  const inv = s => {
    const b = atob(s), u = new Uint8Array(b.length);
    for (let i = 0; i < b.length; i++) u[i] = 255 - b.charCodeAt(i);
    let out = ''; for (let i = 0; i < u.length; i++) out += String.fromCharCode(u[i]);
    return btoa(out);
  };
  const negF32 = s => {
    const b = atob(s), u = new Uint8Array(b.length);
    for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
    const f = new Float32Array(u.buffer);
    for (let i = 0; i < f.length; i++) f[i] = -f[i];
    let out = ''; const v = new Uint8Array(f.buffer);
    for (let i = 0; i < v.length; i++) out += String.fromCharCode(v[i]);
    return btoa(out);
  };
  const oneMinus = s => {
    const b = atob(s), u = new Uint8Array(b.length);
    for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
    const f = new Float32Array(u.buffer);
    for (let i = 0; i < f.length; i++) f[i] = 1 - f[i];
    let out = ''; const v = new Uint8Array(f.buffer);
    for (let i = 0; i < v.length; i++) out += String.fromCharCode(v[i]);
    return btoa(out);
  };
  const o = Object.assign({}, d);
  o.class_names = [d.class_names[1], d.class_names[0]];
  o.n_class = [d.n_class[1], d.n_class[0]];
  o.mean_a = d.mean_b; o.mean_b = d.mean_a;
  o.frames_a = d.frames_b; o.frames_b = d.frames_a;
  if (d.conf_a && d.conf_b){ o.conf_a = d.conf_b; o.conf_b = d.conf_a; }
  o.delta = inv(d.delta);
  if (d.delta_exact) o.delta_exact = negF32(d.delta_exact);
  if (d.auc_exact) o.auc_exact = oneMinus(d.auc_exact);
  o.title = (d.title || '') + ' [sides swapped]';
  return o;
}
function conditionsOf(idx){
  const s = new Set();
  for (const c of idx.contrasts){ s.add(c.class_0); s.add(c.class_1); }
  return [...s].sort();
}
function findPair(a, b){
  for (const c of INDEX.contrasts){
    if (c.class_0 === a && c.class_1 === b) return {c, flip:false};
    if (c.class_0 === b && c.class_1 === a) return {c, flip:true};
  }
  return null;
}
function pairsFor(a){
  return INDEX.contrasts
    .filter(c => c.class_0 === a || c.class_1 === a)
    .map(c => (c.class_0 === a ? c.class_1 : c.class_0));
}
async function applyPair(){
  const a = document.getElementById('sideA').value;
  const b = document.getElementById('sideB').value;
  const msg = document.getElementById('pairmsg');
  if (a === b){ msg.textContent = 'pick two different conditions'; return; }
  const hit = findPair(a, b);
  if (!hit){
    msg.textContent = 'not built. ' + a + ' pairs with: ' + (pairsFor(a).join(', ') || 'nothing');
    return;
  }
  msg.textContent = 'loading ...';
  try {
    const r = await fetch(hit.c.file);
    if (!r.ok) throw new Error(r.status);
    const d = await r.json();
    msg.textContent = hit.flip ? 'sides swapped from ' + hit.c.tag : hit.c.tag;
    load(hit.flip ? flipPayload(d) : d);
  } catch (e) {
    msg.textContent = 'could not load ' + hit.c.file +
      ' (a browser will not fetch alongside a file:// page; serve the directory, ' +
      'or use the file control)';
  }
}
(async () => {
  try {
    const r = await fetch('contrasts_index.json');
    if (!r.ok) return;
    INDEX = await r.json();
    const conds = conditionsOf(INDEX);
    const A = document.getElementById('sideA'), B = document.getElementById('sideB');
    for (const c of conds){
      A.add(new Option(c, c)); B.add(new Option(c, c));
    }
    if (D && D.class_names){
      A.value = D.class_names[0]; B.value = D.class_names[1];
    }
    document.getElementById('pairpick').style.display = '';
    A.addEventListener('change', applyPair);
    B.addEventListener('change', applyPair);
  } catch (e) { /* no index reachable: the file control still works */ }
})();

// ---- snapshot and recording -------------------------------------------------
// A figure reconstructed from the payload in another tool is not the same thing
// as what the viewer showed: the dim threshold, the top-confidence filter and the
// layout all change the picture, and none of them is stored in the payload. So
// the export stamps the settings onto the image. A snapshot is then reproducible
// by reading its own caption.
function settingsLines(){
  const names = {model:'model arrangement', gene:'gene order', auc:'sorted by AUC',
                 delta:'sorted by mean difference', cov0:'flicker, pane 1',
                 cov1:'flicker, pane 2', covd:'flicker, difference'};
  const n = (typeof activeList === 'function') ? activeList().length : 0;
  const sel = [...document.getElementById('filter').selectedOptions].map(o => o.text);
  const aucEl = document.getElementById('aucmin');
  const out = [];
  out.push((D && D.class_names ? D.class_names[0] + '  vs  ' + D.class_names[1] : '') +
           (D && D.n_class ? '   (n = ' + D.n_class[0].toLocaleString() + ' and ' +
            D.n_class[1].toLocaleString() + ')' : ''));
  out.push('dim below ' + thr + '%  ·  top ' + confPct + '% confidence  ·  AUC ≥ ' +
           (aucEl ? (+aucEl.value / 1000).toFixed(3) : '0.500') +
           '  ·  ' + (names[layout] || layout) +
           (sel.length ? '  ·  classes: ' + sel.join(', ') : '') +
           '  ·  zoom ' + view.scale.toFixed(1) + 'x');
  out.push(n.toLocaleString() + ' of ' + (P || 0).toLocaleString() + ' genes active  ·  frame ' +
           frame + '  ·  ' + new Date().toISOString().slice(0, 19).replace('T', ' '));
  return out;
}
function composite(target){
  const ids = Object.keys(off);
  const pad = 10, lab = 18, lineH = 15;
  const lines = settingsLines();
  // Picked genes belong on the image. A snapshot that shows the panes but not
  // which genes were selected records half of what was on screen, and the
  // selection is usually the reason the snapshot is being taken.
  const gl = picks.map(p => (p.on ? '✓ ' : '  ') + p.name);
  const w = Math.max(ids.length * (VIEW + pad) + pad, 560);
  const colW = 150, cols = Math.max(1, Math.floor((w - 2 * pad) / colW));
  const glRows = Math.ceil(gl.length / cols);
  const capH = lines.length * lineH + 10;
  const pickH = gl.length ? (glRows * 14 + 24) : 0;
  const h = VIEW + pad * 2 + lab + capH + pickH;
  if (target.width !== w || target.height !== h){ target.width = w; target.height = h; }
  const g = target.getContext('2d');
  g.fillStyle = '#111'; g.fillRect(0, 0, w, h);
  g.textBaseline = 'top';
  ids.forEach((id, i) => {
    const x = pad + i * (VIEW + pad);
    g.fillStyle = '#9c9'; g.font = '12px system-ui, sans-serif';
    g.fillText(off[id].spec.title, x, pad);
    g.drawImage(off[id].vis, x, pad + lab);
  });
  let y = pad + lab + VIEW + 8;
  g.font = '12px system-ui, sans-serif';
  lines.forEach((s, i) => {
    g.fillStyle = i === 0 ? '#bbb' : '#888';
    g.fillText(s, pad, y); y += lineH;
  });
  if (gl.length){
    y += 6;
    g.fillStyle = '#9c9'; g.font = '11px system-ui, sans-serif';
    g.fillText(picks.length + ' picked, ' + picks.filter(p => p.on).length + ' ticked', pad, y);
    y += 14;
    g.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    gl.forEach((s, i) => {
      const cx = pad + (i % cols) * colW, cy = y + Math.floor(i / cols) * 14;
      g.fillStyle = s.startsWith('✓') ? '#cdc' : '#777';
      g.fillText(s.slice(0, 20), cx, cy);
    });
  }
  return target;
}
function stamp(){
  const d = new Date();
  const p = n => String(n).padStart(2, '0');
  return d.getFullYear() + p(d.getMonth()+1) + p(d.getDate()) + '-' +
         p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds());
}
function saveBlob(blob, name){
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}
document.getElementById('snap').addEventListener('click', () => {
  const c = composite(document.createElement('canvas'));
  c.toBlob(b => saveBlob(b, 'deepviewer-' + stamp() + '.png'), 'image/png');
});
let recorder = null, recCanvas = null, recTimer = null;
document.getElementById('rec').addEventListener('click', e => {
  if (recorder){
    clearInterval(recTimer); recTimer = null;
    recorder.stop(); recorder = null;
    e.target.textContent = 'record'; e.target.style.color = '';
    return;
  }
  if (typeof MediaRecorder === 'undefined'){
    alert('This browser has no MediaRecorder, so recording is unavailable. ' +
          'Snapshot still works.');
    return;
  }
  recCanvas = document.createElement('canvas');
  composite(recCanvas);
  const stream = recCanvas.captureStream(15);
  const types = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
  const mime = types.find(m => MediaRecorder.isTypeSupported(m)) || '';
  recorder = new MediaRecorder(stream, mime ? {mimeType: mime} : undefined);
  const chunks = [];
  recorder.ondataavailable = ev => { if (ev.data.size) chunks.push(ev.data); };
  recorder.onstop = () => saveBlob(new Blob(chunks, {type:'video/webm'}),
                                   'deepviewer-' + stamp() + '.webm');
  recorder.start();
  // composite on its own timer: the pane canvases are redrawn by render(), and
  // captureStream only samples what has been painted since the last frame.
  recTimer = setInterval(() => composite(recCanvas), 1000/15);
  e.target.textContent = 'stop'; e.target.style.color = '#f77';
});

let speed = 600, timer = null;
function retime(){
  if (timer) clearInterval(timer);
  timer = setInterval(() => { if (playing && D){ frame++; render(); } }, speed);
}
document.getElementById('speed').addEventListener('input', e => {
  speed = +e.target.value;
  document.getElementById('spv').textContent = speed + 'ms';
  retime();
});
document.getElementById('spv').textContent = speed + 'ms';
retime();
</script></body></html>
"""
