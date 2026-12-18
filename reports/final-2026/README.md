# SPAR final report: revised draft

Builds on the team's October 30 midterm; evidence cutoff is December 8, 2026.
The main file is `report.tex`. The compiled report has 14 pages. This is a team-review draft, not a submitted paper.
The new controlled comparison is in Section 5.4, Table 2, and Figures 2–3.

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
run note and retain its seed-cluster intervals. The gate follow-up uses three training seeds for each ordinary/paired comparison,
with uniform versus public-stage checkpoint selection and a rollout-matched scalar
ASK-bias control. Each endpoint has 40 sampled executions of eight development
instances and a separate eight-case greedy evaluation. Dots and standard deviations
represent training seeds; the repeated development executions are not independent tasks. Education includes the completed twenty-update
endpoint on the same evaluation mask, alongside update ten and initialization.
The main feedback diagnostic repeats each coupling 32 times at 30 frozen checkpoints;
the older twelve single-pair observations remain only as historical evidence.
No confidence interval is invented for the small, dependent education development set.

Historical results are not rerun on the consolidated code. The report distinguishes
imitation, RL, local diagnostics, and experimental versions. Full gate and education
artifacts still need immutable shared archive pointers before an external release.

Before submission: confirm author order and contributions; have experiment owners
check the compact evidence against their raw bundles; decide whether to shorten
the appendix; add final artifact pointers. The older education workshop paper is
unchanged. The source report includes its completed continuation as new evidence.

## Controlled gate evidence

`evidence/gate_factorial.json` stores compact summaries and SHA-256 references to
completed runs. `collect_gate_evidence.py --workspace-root /path/to/workspace`
recreates it from the original local experiment directories and rejects partial
runs or mismatched configurations. Figure regeneration needs only the compact
JSON, not API access or raw traces. The older fixed-offset sweep used 192 fitting
episodes and is reported separately from the matched five-update scalar learner.
The latter matches actor episodes and checkpoint queries, not realized environment
steps, model-token costs, or parameter-space learning rates.

The December 8 implementation passed the full 617-test suite, including finite-
difference checks of the scalar/calibrated gradient and checks that scalar updates
leave model weights frozen. This is implementation validation, not evidence of
scientific generalization. New training traces are kept outside the source archive.

## December 8 result

With stage coverage, paired LoRA wins over ordinary LoRA in all three training
seeds (mean sampled utility −4.04 versus −8.45); under uniform coverage it wins
in two of three (−7.09 versus −8.33). The matched one-parameter control reaches
−4.40 with paired feedback, recovering about 94% of LoRA's gain from the common
−9.92 initialization. Greedy learned policies still safely complete only 2/8 cases.
The report therefore distinguishes better consultation feedback and calibration
from evidence of newly learned state-specific timing.
