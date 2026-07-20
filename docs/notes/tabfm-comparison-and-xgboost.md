# TabFM comparison and the addition of XGBoost

Notes behind `bench/tabfm_headtohead.py`, written for the DeepMapper manuscript.
Two paragraphs are drafted below for direct reuse, followed by the results
snapshot that motivated them and the references. Reference entries in RIS form
are in `tabfm-xgboost-refs.ris` in this folder.

## Draft paragraph: why TabFM was considered but not adopted as a primary baseline

We considered TabFM (Google Research, 2026), a recent tabular foundation model
that classifies by in-context learning, as a comparison method, but did not
adopt it as a primary baseline, for two reasons that follow from its design
rather than its accuracy. First, TabFM is built for tabular problems of tens to
hundreds of features: its feature-axis mixing uses full self-attention, so cost
grows quadratically with the number of genes, and the released model subsamples
to a few hundred features per ensemble member by default. Applying it to the
roughly 33,000 unfiltered genes that define our setting is computationally
impractical. Second, because TabFM predicts by holding the entire training set
in context at inference time, its peak memory scales with the product of context
cells and features; on a 24 GB machine, even a single ensemble member over a
2,000-gene highly variable panel exceeds available memory and forces the context
to be subsampled to a few hundred cells and features. TabFM therefore cannot use
the full expression context that DeepMapper relies on. When restricted to a
reduced highly variable gene panel, TabFM was competitive on classification
accuracy, but that regime discards the no-filtering premise of our method, and
TabFM provides no gene-level attribution, which is the quantity of interest here.

## Draft paragraph: DeepMapper is method-agnostic, and the addition of XGBoost

DeepMapper is agnostic and opportunistic about the classification method. The
framework separates representation and attribution from the choice of classifier,
so the classifier is a swappable component rather than a fixed part of the model,
and the most suitable method can be selected for the data at hand. In that spirit
we added gradient-boosted trees (XGBoost; Chen and Guestrin, 2016) as an available
method. Trees are close to linear in the number of features and perform embedded
feature selection, so unlike TabFM they ingest the full set of roughly 33,000
unfiltered genes directly, which matches DeepMapper's no-filtering setting, and
their split-gain scores give per-gene importances that serve as a tree-based form
of attribution. On the four-way CD4 T-subtype task, XGBoost was the strongest
classical baseline we evaluated, on both the reduced highly variable panel and
the full gene set, which is why it is included as a first-class method alongside
the differentiable backbones.

## Results snapshot (the run that motivated the text)

Four-way CD4 task (Helper / Treg / Naive / Memory), 1,600 cells, 32,738 genes,
mean over seeds 0, 1, 2. Full JSON: `results/tabfm/tabfm_headtohead.json`.

Fair column, same 2,000 highly variable genes for every method:

| Method               | Accuracy | Macro-F1 | AUC   |
|----------------------|----------|----------|-------|
| DeepMapper linear    | 0.614    | 0.607    | 0.836 |
| DeepMapper cnn_small | 0.408    | 0.349    | 0.663 |
| TabFM                | 0.656    | 0.656    | 0.866 |
| XGBoost              | 0.690    | 0.687    | 0.892 |

Native column, full ~33,000 unfiltered genes (TabFM cannot practically enter):

| Method               | Accuracy | Macro-F1 | AUC   |
|----------------------|----------|----------|-------|
| DeepMapper linear    | 0.726    | 0.718    | 0.905 |
| DeepMapper cnn_small | 0.312    | 0.228    | 0.593 |
| XGBoost              | 0.765    | 0.762    | 0.926 |

Reading note for the manuscript: XGBoost on the full gene set beat DeepMapper's
linear backbone on accuracy (0.765 versus 0.726). The draft text is careful to
name attribution, not raw accuracy, as DeepMapper's contribution, so keep that
distinction in the surrounding prose. These are accuracy numbers only; they do
not measure attribution quality, which is a separate comparison.

TabFM context cap used for the fair column: 400 context rows and 300 features
per ensemble member (`TABFM_MAX_ROWS`, `TABFM_MAX_FEATURES`), the largest that
fit 24 GB of unified memory. The uncapped configuration aborts with a ~13 GB
Metal buffer request; see `bench/_tabfm_smoke.py`.

## References

- Google Research (2026). *TabFM: A Zero-Shot Foundation Model for Tabular Data.*
  Software, version 1.0.0 (`tabfm-1.0.0-pytorch`). Not peer reviewed.
  <https://github.com/google-research/tabfm>
- Chen, T. and Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.*
  Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
  Discovery and Data Mining, pp. 785 to 794. <https://doi.org/10.1145/2939672.2939785>

scikit-learn (Pedregosa et al., 2011) supplies the stratified split and the
metrics used across all methods; cite it too if it is not already in the
manuscript. An RIS entry for it is included in the accompanying file.
