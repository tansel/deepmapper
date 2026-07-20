import sys, time, warnings; sys.path.insert(0,"."); warnings.filterwarnings("ignore")
import numpy as np
def log(m): print(m, flush=True)
from pydeepmapper.io import load_10x_populations, highly_variable_subset
from sklearn.model_selection import train_test_split
from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch as T
specs=[("data/cd4/cd4_t_helper","Helper"),("data/cd4/regulatory_t","Treg"),("data/cd4/naive_t","Naive"),("data/cd4/memory_t","Memory")]
ds=load_10x_populations(specs, normalize=True, n_per_class=300, seed=0)
sub,_=highly_variable_subset(ds, n_top_genes=500)
X=np.asarray(sub.X,dtype=np.float32); y=ds.y.astype(np.int64)
idx=np.arange(len(y)); tr,te=train_test_split(idx,test_size=0.25,stratify=y,random_state=0)
te=te[:120]
for dev in ("mps","cpu"):
    try:
        t=time.time(); model=T.load(device=dev); log(f"[{dev}] model loaded ({time.time()-t:.0f}s)")
    except Exception as e:
        log(f"[{dev}] load FAILED: {type(e).__name__}: {e}"); continue
    for ne in (4, 8):
        try:
            clf=TabFMClassifier(model=model, n_estimators=ne, batch_size=32)
            clf.fit(X[tr],y[tr])
            t=time.time(); p=clf.predict(X[te]); dt=time.time()-t
            log(f"[{dev}] n_est={ne} test={len(te)}: predict {dt:.1f}s acc={(p==y[te]).mean():.3f}")
        except Exception as e:
            log(f"[{dev}] n_est={ne} FAILED: {type(e).__name__}: {str(e)[:120]}")
