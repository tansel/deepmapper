"""Fast correctness + timing smoke for TabFM on HVG-reduced CD4 data.
Confirms TabFM predict is practical at ~2000 features before the full bench.
Run: conda run --no-capture-output -n deepmapper python -u bench/_tabfm_smoke.py
"""
import sys, time, warnings
sys.path.insert(0, "."); warnings.filterwarnings("ignore")
import numpy as np

def log(m): print(m, flush=True)

from pydeepmapper.io import load_10x_populations, highly_variable_subset

specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
         ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
t = time.time()
ds = load_10x_populations(specs, normalize=True, n_per_class=400, seed=0)
log(f"loaded X{ds.X.shape} ({time.time()-t:.0f}s)")
sub, keep = highly_variable_subset(ds, n_top_genes=2000)
X = np.asarray(sub.X, dtype=np.float32); y = sub.y
log(f"HVG-reduced to {X.shape[1]} genes")

from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
log(f"train {Xtr.shape} test {Xte.shape}")

from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch as T
t = time.time(); model = T.load(); log(f"model loaded ({time.time()-t:.0f}s)")
clf = TabFMClassifier(model=model)
t = time.time(); clf.fit(Xtr, ytr); log(f"fit done ({time.time()-t:.0f}s)")
t = time.time(); p = clf.predict(Xte); log(f"predict done ({time.time()-t:.0f}s)")
acc = float((p == yte).mean())
log(f"SMOKE OK: tabfm 4-class acc={acc:.3f} on {len(yte)} test cells")
