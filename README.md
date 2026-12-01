# DeepMapper

[![DOI](https://zenodo.org/badge/762747948.svg)](https://doi.org/10.5281/zenodo.20967454)

**Keep every gene, read the state as a signed gene set.** DeepMapper keeps every feature
(no highly-variable-gene selection, no dimension reduction) and tests which named gene
sets carry a cell state when the classifier is scored on donors, patients or cells kept
out of fitting. Its `chords` module finds *gene chords*: sets of individually weak genes,
some rising and some falling, that separate a state once each member's direction is
applied, and that a variance filter removes before clustering begins. The original
imagified backbones and attribution remain as an optional candidate proposer; in our
hands attribution did not choose better genes than a t statistic, so every claim should
rest on fitting a named set and scoring it on data kept out of fitting. An optional
de-novo step recovers transcripts absent from the reference annotation.

## Install

```bash
pip install pydeepmapper                 # core engine: run(X, y) + linear/mlp/cnn + attribution
pip install "pydeepmapper[io]"           # + 10x / h5ad loaders (scanpy, anndata)
pip install "pydeepmapper[backbones]"    # + ResNet / ViT / timm backbones
pip install "pydeepmapper[denovo]"       # + de-novo ingestion (biopython; external tools below)
pip install "pydeepmapper[all]"          # everything
```

From a clone:

```bash
git clone https://github.com/tansel/deepmapper.git
cd deepmapper
pip install -e ".[dev]"
python -m pytest
```

## Quickstart: gene chords

```python
import numpy as np
from pydeepmapper.chords import GeneChordDetector, score_chord, read_chord_text

X = ...            # (n_cells, n_genes), library-size normalised and log transformed, UNFILTERED
y = ...            # 0 or 1 per cell; 1 is the state being read (memory, stimulated, tumour)
genes = [...]      # one symbol per column
donor = [...]      # one donor, patient or library id per cell

det = GeneChordDetector(seed=0)                 # bands 201-400, 401-600, 601-800 by |t|
findings = det.fit(X, y, genes, groups=donor)   # ranks, signs and fits on some donors, scores the rest
print(findings.summary())
#   band    n      p  unweighted   signed   fitted    gain  matched null  pass
#  201-400 200  0.235      0.782   0.914    0.890  +0.132  0.611 (max 0.655)  yes

chord = findings.chords[0]
chord.to_text("memory_chord.tsv")              # gene, sign, AUC, mean difference: the portable form
findings.to_json("memory_chords.json")         # the record: split, seed, nulls, every member

# on another dataset, with no fitting at all:
members, signs = read_chord_text("memory_chord.tsv")
per_cell = score_chord(X_new, genes_new, members, signs)
```

Each chord is read three ways on cells kept out of ranking, signing and fitting: the
unweighted mean of z-scores, the signed mean using training-split directions, and a
logistic regression. If a fraction `p` of members move against the majority, the
unweighted mean keeps about `1 - 2p` of the signed shift, which is why signing matters
and fitted weights add little. A chord passes only when its signed mean beats every
abundance-matched null set of the same size. `det.test_set(X, y, genes, members,
groups=donor, signs=...)` reads a published set the same way.

The split runs over `groups`. Splitting over cells, or over libraries that coincide with
the label (one library per sorted population), is allowed and warned about, because the
state cannot then be told from the batch.

## Quickstart: the attribution pipeline (candidate proposer)

```python
import numpy as np
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run

cfg = DeepMapperConfig(n_passes=3, backbone=BackboneSpec(kind="mlp"))
findings = run(X, y, cfg, feature_names=genes)

for name, freq, importance in findings.ranking(20):
    print(name, round(freq, 3), round(importance, 4))   # candidate genes, ranked
```

Treat the ranking as a list of candidates and test it with `GeneChordDetector.test_set`
on data the network never saw. Swap the backbone with `BackboneSpec(kind=...)`: `mlp`
(default), `linear`, `cnn`, `cnn_small`, `resnet18`, `vit_cct`, `timm:<name>`, or
`conv_vae`. For a fast, exact linear check:

```python
from pydeepmapper import linear_baseline
clf, scaler, ranking = linear_baseline.fit(X, y, feature_names=genes)
```

## How it works

1. Keep every feature. No HVG, no PCA.
2. Lay the feature vector out as a small pseudo-image, one pixel per feature, under a
   seeded permutation.
3. Train the backbone, attribute per pixel, project back to per-feature importance.
4. Repeat over N arrangements and accumulate into a ranking plus stability statistics.

## Documentation

The full docs site is at **https://tansel.github.io/deepmapper/** (built with MkDocs
Material; the API reference is generated from the docstrings). In the repo:

- **[User manual](docs/USER_MANUAL.md)** is the full guide: configuration, data
  loading, evaluation, attribution, early stopping, de-novo recovery, and the package
  layout.
- **[Reproducibility map](docs/REPRODUCIBILITY.md)** maps every figure to its
  script and dataset.
- **[Data sources](docs/data-sources.md)** lists the dataset accessions.
- **[bench/](bench/)** holds the analysis scripts.

Build the docs locally with `pip install -e ".[docs]"` then `mkdocs serve`.

## Using DeepMapper with Claude

The repo ships a [Claude Code](https://claude.com/claude-code) skill at
`.claude/skills/deepmapper/SKILL.md`. Open the repo in Claude Code and ask, for
example, "analyse this h5ad with DeepMapper and tell me which genes separate the
states". Claude loads your data, runs the linear baseline and the pipeline, and reads
back the chords it finds. See [docs/claude-skill.md](docs/claude-skill.md).

## Reproducing the analyses

```bash
pip install -e ".[all]"
bash scripts/download_data.sh
python bench/ribosomal_validation.py     # Fig 1, and so on (see docs/REPRODUCIBILITY.md)
```

## Citation

If you use DeepMapper, please cite the peer-reviewed article (see
[`CITATION.cff`](CITATION.cff)):

> Ersavas T., Smith M.A., Mattick J.S. (2024). *Novel applications of Convolutional
> Neural Networks in the age of Transformers.* **Scientific Reports** 14.
> https://doi.org/10.1038/s41598-024-60709-z

To cite this software release specifically, use the archived version on Zenodo
(the concept DOI always resolves to the latest release): https://doi.org/10.5281/zenodo.20967454

## License

Licensed under the **Apache License, Version 2.0**, see [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE). Apache-2.0 is permissive (commercial use, modification, and
redistribution allowed) and adds an explicit patent grant covering the method.
