# SPAR final report: first draft

Builds on the team's October 30 midterm; evidence cutoff is December 7, 2026.
The main file is `report.tex`. This is a team-review draft, not a submitted paper.

## Build

From this directory:

```sh
python make_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

Figure regeneration needs Matplotlib (rendered here with version 3.9.4). The source archive includes the generated
PDF figures, so LaTeX compilation alone does not require Python. `sparreport.cls`
is preserved from the supplied midterm, using its `final` option. Bibliography
entries remain in `references.bib`; report sections are separate editable files.

## Evidence

`evidence/` contains compact plotting inputs and source SHA-256 hashes, not raw
training traces or credentials. Calendar values are transcribed from PR #28's
run note and retain its seed-cluster intervals. Gate values are extracted from
twelve matching saved public views. Education includes the completed twenty-update
endpoint on the same evaluation mask, alongside update ten and initialization.
No confidence interval is invented for the single-pair diagnostic or the small,
dependent education development set.

Historical results are not rerun on the consolidated code. The report distinguishes
imitation, RL, local diagnostics, and experimental versions. Full gate and education
artifacts still need immutable shared archive pointers before an external release.

Before submission: confirm author order and contributions; have experiment owners
check the compact evidence against their raw bundles; decide whether to shorten
the appendix; add final artifact pointers. The older education workshop paper is
unchanged. The source report includes its completed continuation as new evidence.
