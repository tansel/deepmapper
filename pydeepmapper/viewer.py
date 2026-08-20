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

The dimming control is the point of the thing: below a threshold on |delta|,
pixels are pushed dark, so the ones that move stand out of a field of noise.

ON THE 2D-VERSUS-1D QUESTION, because it is easy to get backwards. The pixel
values are per-gene numbers. Laying them on a square grid or a single strip
changes only where they are drawn, so the difference map, the discrimination
map and every statistic here are IDENTICAL under both layouts. Toggle the
layout in the viewer and the same pixels light up in different places.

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
import math
from typing import Optional, Sequence

import numpy as np


def _auc_per_feature(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Univariate AUC per column, via rank sums. Ties handled by average rank."""
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.full(X.shape[1], 0.5)
    out = np.empty(X.shape[1])
    for lo in range(0, X.shape[1], 2000):
        blk = X[:, lo:lo + 2000]
        order = np.argsort(blk, axis=0, kind="stable")
        ranks = np.empty_like(order, dtype=np.float64)
        rows = np.arange(blk.shape[0])[:, None]
        np.put_along_axis(ranks, order, np.broadcast_to(rows + 1.0, order.shape), axis=0)
        u = ranks[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2.0
        out[lo:lo + 2000] = u / (n1 * n0)
    return out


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
          n_frames: int = 12, title: str = "DeepViewer",
          seed: int = 0) -> str:
    """Write a self-contained DeepViewer HTML.

    X            samples x features, dense or sparse (converted per block)
    y            binary labels
    perm         feature -> pixel arrangement. Default is row-major identity,
                 which is the honest default: any other arrangement is a
                 choice the caller should make explicitly, and the viewer
                 records which one was used.
    n_frames     individual samples per class embedded for the animation
    """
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

    rng = np.random.default_rng(seed)
    pick_a = rng.choice(ia, min(n_frames, len(ia)), replace=False)
    pick_b = rng.choice(ib, min(n_frames, len(ib)), replace=False)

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
        "mean_a": _b64(_q8(mean_a, lo, float(np.percentile(mean_a, 99.5)) or hi)),
        "mean_b": _b64(_q8(mean_b, lo, float(np.percentile(mean_b, 99.5)) or hi)),
        "delta": _b64(_q8(delta, -dmax, dmax)),
        "delta_max": dmax,
        "auc": _b64(_q8(np.abs(auc - 0.5), 0.0, amax)),
        "auc_max": amax,
        "frames_a": frames_a,
        "frames_b": frames_b,
        "value_range": [lo, hi],
    }
    html = _HTML.replace("__PAYLOAD__", json.dumps(payload))
    with open(out_html, "w") as fh:
        fh.write(html)
    return out_html


_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>DeepViewer</title>
<style>
 body{margin:0;background:#111;color:#ddd;font:13px/1.45 system-ui,sans-serif}
 header{padding:10px 14px;border-bottom:1px solid #333;display:flex;gap:18px;
        align-items:center;flex-wrap:wrap}
 h1{font-size:15px;margin:0;font-weight:600}
 .panes{display:flex;gap:12px;padding:12px;flex-wrap:wrap}
 .pane{background:#181818;border:1px solid #2c2c2c;border-radius:6px;padding:8px}
 .pane h2{font-size:12px;margin:0 0 6px;font-weight:600;color:#bbb}
 canvas{display:block;image-rendering:pixelated;cursor:crosshair;background:#000}
 label{display:flex;gap:6px;align-items:center;color:#aaa}
 input[type=range]{width:130px}
 button{background:#222;color:#ddd;border:1px solid #3a3a3a;border-radius:4px;
        padding:4px 10px;cursor:pointer}
 button:hover{background:#2a2a2a}
 #tip{position:fixed;pointer-events:none;background:#000;border:1px solid #444;
      padding:5px 8px;border-radius:4px;font-size:12px;display:none;z-index:9}
 #picked{padding:0 14px 14px;color:#9c9}
 code{color:#8bd}
 .note{color:#888;max-width:70ch;padding:0 14px 10px}
</style></head><body>
<header>
  <h1 id="ttl">DeepViewer</h1>
  <label>dim below |Δ| <input type="range" id="thr" min="0" max="100" value="20"><span id="thrv"></span></label>
  <label><input type="checkbox" id="strip"> gene order (1D) instead of model arrangement</label>
  <button id="play">pause</button>
  <button id="clear">clear picks</button>
  <span id="meta" style="color:#888"></span>
</header>
<div class="note" id="layoutnote"></div>
<div class="panes" id="panes"></div>
<div id="picked"></div>
<div id="tip"></div>
<script>
const D = __PAYLOAD__;
const dec = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const perm = new Int32Array(dec(D.perm).buffer);
const meanA = dec(D.mean_a), meanB = dec(D.mean_b);
const delta = dec(D.delta), auc = dec(D.auc);
const framesA = D.frames_a.map(dec), framesB = D.frames_b.map(dec);
const P = D.n_features, S = D.side;
document.getElementById('ttl').textContent = D.title;
document.getElementById('meta').textContent =
  `${P.toLocaleString()} features · ${S}×${S} grid · ${D.n_samples.toLocaleString()} samples ` +
  `(${D.n_class[0]} / ${D.n_class[1]})`;
document.getElementById('layoutnote').textContent =
  'Layout is a drawing choice. Unchecked shows the arrangement the model saw; ' +
  'checked shows plain gene order. The same per-gene numbers appear in both, so ' +
  'the difference map, the AUC map and every statistic are identical: only the ' +
  'positions move. What the arrangement changes is what a convolutional model ' +
  'attributes, because convolution mixes each pixel with its spatial neighbours, ' +
  'and under a random arrangement those neighbours are unrelated genes.';

// pixel index -> feature index (inverse of perm)
const inv = new Int32Array(S*S).fill(-1);
for (let f=0; f<P; f++) inv[perm[f]] = f;

const panes = [
  {id:'a', title:D.class_names[0]+' (mean, animates)', kind:'frames', frames:framesA, mean:meanA},
  {id:'b', title:D.class_names[1]+' (mean, animates)', kind:'frames', frames:framesB, mean:meanB},
  {id:'d', title:'difference  mean('+D.class_names[1]+') − mean('+D.class_names[0]+')', kind:'delta'},
  {id:'u', title:'per-gene AUC (individual discrimination)', kind:'auc'},
];
const CELL = 2, W = S*CELL;
const ctxs = {};
const host = document.getElementById('panes');
for (const p of panes){
  const d = document.createElement('div'); d.className='pane';
  d.innerHTML = `<h2>${p.title}</h2>`;
  const c = document.createElement('canvas'); c.width=W; c.height=W;
  c.style.width = Math.min(W, 300)+'px'; c.style.height = Math.min(W,300)+'px';
  d.appendChild(c); host.appendChild(d);
  ctxs[p.id] = {ctx:c.getContext('2d'), canvas:c, spec:p};
  c.addEventListener('mousemove', e => hover(e, c));
  c.addEventListener('mouseleave', () => tip.style.display='none');
  c.addEventListener('click', e => pick(e, c));
}
const tip = document.getElementById('tip');
let frame = 0, playing = true, thr = 20, strip = false;

// Where feature f is drawn. Unchecked: the arrangement the model saw, which
// scatters neighbouring genes at random. Checked: plain gene order, i.e. the
// 1D vector wrapped to fill the same square. Same values either way.
function xyOf(f){
  const px = strip ? f : perm[f];
  return [px % S, Math.floor(px / S)];
}
function featureAt(cx, cy){
  const px = cy*S + cx;
  if (strip) return px < P ? px : -1;
  return px < inv.length ? inv[px] : -1;
}
function draw(){
  const cut = thr/100 * 255/2;          // |delta| is centred at 127
  for (const k in ctxs){
    const {ctx, spec} = ctxs[k];
    const img = ctx.createImageData(W, W);
    const src = spec.kind==='frames' ? (spec.frames.length ? spec.frames[frame % spec.frames.length] : spec.mean)
              : spec.kind==='delta' ? delta : auc;
    for (let f=0; f<P; f++){
      const [x,y] = xyOf(f);
      const dv = Math.abs(delta[f] - 127.5);
      const dim = dv < cut ? 0.10 : 1.0;
      let r,g,b;
      const v = src[f];
      const G = x => Math.pow(Math.max(0,Math.min(1,x)), 0.45);   // gamma: lift low values
      if (spec.kind==='delta'){
        const s = (v-127.5)/127.5;
        const m = 255*G(Math.abs(s));
        r = s>0 ? m : 0; g = 0.25*m; b = s<0 ? m : 0;
      } else if (spec.kind==='auc'){
        const m = 255*G(v/255);
        r = m; g = 0.78*m; b = 0.24*m;
      } else {
        r = g = b = 255*G(v/255);
      }
      const a = 255;
      for (let dy=0; dy<CELL; dy++) for (let dx=0; dx<CELL; dx++){
        const o = ((y*CELL+dy)*W + (x*CELL+dx))*4;
        img.data[o]   = r*dim;
        img.data[o+1] = g*dim;
        img.data[o+2] = b*dim;
        img.data[o+3] = a;
      }
    }
    ctx.putImageData(img, 0, 0);
  }
}
function hover(e, c){
  const r = c.getBoundingClientRect();
  const cx = Math.floor((e.clientX-r.left)/r.width*S);
  const cy = Math.floor((e.clientY-r.top)/r.height*S);
  const f = featureAt(cx, cy);
  if (f < 0 || f >= P){ tip.style.display='none'; return; }
  const nm = D.names ? D.names[f] : ('feature '+f);
  const dv = ((delta[f]-127.5)/127.5*D.delta_max).toFixed(4);
  const av = (0.5 + auc[f]/255*D.auc_max).toFixed(3);
  tip.innerHTML = `<b>${nm}</b><br>Δ ${dv}<br>AUC ${av} (distance from chance)`;
  tip.style.left = (e.clientX+12)+'px'; tip.style.top = (e.clientY+12)+'px';
  tip.style.display = 'block';
}
const picks = [];
function pick(e, c){
  const r = c.getBoundingClientRect();
  const f = featureAt(Math.floor((e.clientX-r.left)/r.width*S),
                      Math.floor((e.clientY-r.top)/r.height*S));
  if (f<0 || f>=P) return;
  const nm = D.names ? D.names[f] : ('feature '+f);
  if (!picks.includes(nm)) picks.push(nm);
  document.getElementById('picked').innerHTML =
    '<b>picked genes (' + picks.length + '):</b> <code>' + picks.join(', ') + '</code>';
}
document.getElementById('thr').addEventListener('input', e => {
  thr = +e.target.value; document.getElementById('thrv').textContent = thr+'%'; draw();
});
document.getElementById('strip').addEventListener('change', e => { strip = e.target.checked; draw(); });
document.getElementById('play').addEventListener('click', e => {
  playing = !playing; e.target.textContent = playing ? 'pause' : 'play';
});
document.getElementById('clear').addEventListener('click', () => {
  picks.length = 0; document.getElementById('picked').innerHTML = '';
});
document.getElementById('thrv').textContent = thr+'%';
draw();
setInterval(() => { if (playing){ frame++; draw(); } }, 600);
</script></body></html>
"""
