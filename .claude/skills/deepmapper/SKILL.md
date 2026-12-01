---
name: deepmapper
description: Run a DeepMapper analysis with Claude. Use this when the user wants to analyse a single-cell RNA-seq or other high-dimensional omics matrix WITHOUT dimension reduction, find the genes that separate a cell state (including distributed "gene chords" that only matter in combination), attribute a classifier back to named features, compare against a linear baseline, or reproduce one of the example analyses. Triggers on "analyse this with DeepMapper", "find gene chords", "which genes separate these states", "no-filtering / keep every feature", "attribute back to genes", or "reproduce a DeepMapper analysis figure".
---

# Using DeepMapper

DeepMapper keeps every feature (no HVG selection, no PCA) and reads a cell state as a
signed gene set. Its `chords` module finds gene chords: sets of individually weak genes,
some rising and some falling, that separate a state once each member's direction is
applied, evaluated on donors or patients kept out of fitting and against
abundance-matched null sets. The imagified backbones and attribution are an optional
candidate proposer; attribution did not choose better genes than a t statistic in the
paper, so never report an attribution ranking as a result on its own.

Follow this workflow. Read the real signatures in `docs/USER_MANUAL.md` or the API
reference; do not invent parameters.

## 1. Confirm the environment

```bash
python -c "import pydeepmapper; print('ok')" || pip install "pydeepmapper[all]"
```

The pure core imports with the standard library only. Loading 10x / h5ad data needs
the `[io]` extra; the image backbones need `[backbones]`.

## 2. Get the matrix and labels

Ask the user for the data if it is not already in hand. Do not filter or run PCA;
DeepMapper wants the full matrix.

```python
from pydeepmapper.io import load_h5ad, load_10x_populations

ds = load_h5ad("data.h5ad", label_key="cell_type")          # one AnnData file
# or merge FACS-sorted 10x matrices:
ds = load_10x_populations([("data/naive/", "naive"),
                           ("data/memory/", "memory")], n_per_class=2000, seed=0)
X, y, genes = ds.X, ds.y, ds.var_names
```

If the user hands you a plain matrix, use it directly: `X` is `(n_cells, n_genes)`,
`y` is integer labels, `genes` is the feature names.

## 3. Find and test chords (the main analysis)

```python
from pydeepmapper.chords import GeneChordDetector
det = GeneChordDetector(seed=0)                   # bands 201-400, 401-600, 601-800 by |t|
findings = det.fit(X, y, genes, groups=donor)     # y in {0, 1}; groups = donor, patient or library
print(findings.summary())
findings.chords[0].to_text("chord.tsv")           # portable signed gene list
findings.to_json("chords.json")                   # the record
```

Always pass `groups=` when a donor, patient or library id exists. The module warns
when the split runs over cells or when every group carries one label (one library per
sorted population): in both cases the state cannot be told from the batch, and the
report must say so. A chord "passes" only when its signed mean beats every
abundance-matched null set; read `null_matched` before claiming anything about the
named genes rather than about the reading.

To test a published set, a pathway or a ribosomal family the same way:

```python
chord = det.test_set(X, y, genes, members, groups=donor, signs=None)   # signs from training split
```

## 4. Run a fast linear check

The linear backbone is exact, deterministic, and quick. It tells you immediately
whether the signal is there before spending time on the CNN.

```python
from pydeepmapper import linear_baseline
clf, scaler, ranking = linear_baseline.fit(X, y, feature_names=genes)
print(linear_baseline.top_genes(ranking, 20))
```

## 5. Optional: propose candidates with the attribution pipeline

```python
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run

cfg = DeepMapperConfig(n_passes=3, backbone=BackboneSpec(kind="mlp"))
findings = run(X, y, cfg, feature_names=genes)

for name, freq, importance in findings.ranking(20):
    print(name, round(freq, 3), round(importance, 4))
```

Start with `n_passes=3` for a quick look. For a publishable ranking raise it (10 to
30) until the top-k membership stops changing between two halves of the runs. Then
hand the top genes to `det.test_set` on cells the network never saw; that score, not
the attribution ranking, is the result.

## 6. Interpret with care

- A feature is trustworthy only when it has BOTH a high selection frequency (picked
  in most passes) and a high median importance.
- The CNN ranking should roughly agree with the linear ranking. If it does not, the
  model is probably undertrained; check `findings.accuracies` and `stop_epochs`.
- Report the ribosomal / interferon / lncRNA finding as a MODULE (a set of
  interchangeable genes), not a fixed gene list. The moderate gene-level overlap
  across seeds is the gene-chord point, not noise.
- Do not over-read one run. Re-run with more passes or seeds before making a claim.

## 7. Class calls on cells kept out of fitting

```python
from pydeepmapper.evaluate import evaluate
res = evaluate(X, y, cfg, class_names=ds.label_names)
print(res.accuracy, res.macro_f1)
```

## Reproducing an analysis figure

`docs/REPRODUCIBILITY.md` maps every figure to its script. Install, fetch the public
data, then run the script from the repo root:

```bash
pip install -e ".[all]"
bash scripts/download_data.sh
python bench/ribosomal_validation.py     # Fig 1, and so on
```

## Pitfalls to avoid

- Do not select highly variable genes or run PCA first. That throws away the
  distributed signal DeepMapper exists to recover.
- Do not use `resnet18` on sparse single-cell data. Its ImageNet stem downsamples
  hard and destroys the single-pixel gene signal. Use `mlp` (the default), then `linear`.
- On Apple GPUs set `PYTORCH_ENABLE_MPS_FALLBACK=1` and keep attribution bounded with
  `attribution_samples` and `ig_internal_batch` on large gene sets.
- Keep runs reproducible by fixing `config.seed`; the arrangements are seeded from it.
