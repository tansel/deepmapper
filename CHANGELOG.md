# Changelog

Dates are the release date. Versions follow the `version` field of
`pyproject.toml`. Each release is archived on Zenodo under the concept DOI
[10.5281/zenodo.20967454](https://doi.org/10.5281/zenodo.20967454), which
always resolves to the most recent one.

## 1.1.1, 7 December 2026

- `chords`: `null_exclude_top` draws the matched null sets from genes as weak
  as the band under test, so a null is no longer drawn from the strong genes a
  band was selected against. The previous behaviour compared a selected band
  with a pool that included the top-ranked genes, which flattered the band.
- History: a 39 MB video file committed by accident in August 2026 was removed
  from the unpushed commits before this release. Published commits and the
  v1.0.x tags are unchanged.

## 1.1.0, 7 December 2026

- New `chords` module. `GeneChordDetector` finds sets of individually weak
  genes that separate a named contrast when read as a mean of signed z-scores.
  Members, signs and standardisation statistics come from a training split, and
  `split_by_group` supports splitting on donor or any other grouping variable
  so directions are never learnt on the cells they are scored in. A chord
  writes to text and reads back as a member list with signs, so it can be
  published and applied to a new cohort with nothing fitted.
- `Chord`, `ChordMember` and `ChordFindings` carry the result, with
  `summary()`, `to_dict()`, `to_json()` and `to_text()`.
- `score_chord` reads a published member list and sign vector against any
  matrix, standardising within the matrix it is given.
- DeepViewer: an interactive viewer for a contrast, with four layouts, zoom,
  gene search, per-gene AUC and delta filters, pair-difference panes, a picked
  gene list, snapshots and loadable payloads. Dimmed pixels are not selectable
  and a readout is marked approximate when the payload holds no exact values.
- The default backbone is now mlp, with linear second and cnn third. This
  changes results for anyone who relied on the previous default. The reason is
  in the attribution work: mlp passes the randomisation checks on these data
  and cnn does not.
- DeepMapper can run on a chosen subset of the vocabulary, and features can be
  excluded in both the runner and the viewer.

## 1.0.2, 28 June 2026

Archive trigger for the Zenodo DOI. No code change.

## 1.0.1 and 1.0.0, June 2026

First public releases, accompanying Ersavas, Smith and Mattick, *Scientific
Reports* 14 (2024), [doi:10.1038/s41598-024-60709-z](https://doi.org/10.1038/s41598-024-60709-z).
