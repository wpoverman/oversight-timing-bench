# Final-report consolidation, December 7

This branch starts from main `23acda4`. It prepares a reviewable integration and
first report draft; it does not claim that historical runs used this combined code.

## Included work

- PR #22: stored Tinker authentication and the November migration baseline and
  forced-ASK records, preserving the original commits' authorship.
- PR #25: the incremental migration reward audit and warm-start plan, without
  replaying its already-merged parent stack. The one-completion threshold is
  explicitly a smoke check, not sufficient readiness for a long RL comparison.
- PR #28: mixed calendar ownership, disclosure counting once per channel/object,
  held-out styles, grouped uncertainty, and run notes. Calendar generator and
  dynamics identifiers are now recorded in actor settings. These identifiers do
  not alter the specification digests of the PR's held-out cases.
- The local December 1 preflight: symmetric ledger review with explicit knowledge
  limits; owner-mode public twins; separate utility/return/stopping metrics;
  corrected offline estimators; and the constrained binary-gate pilot and tests.
- PR #26's failed-attempt note. Its authentication implementation duplicates #22.

PR #23's capped forced-ASK option is deferred. No PR is closed automatically by
this consolidation. There are no new paid training results here.

## Experimental compatibility

Historical reviewer modes and the free actor's default `legacy` paired
normalization remain available. Select `--paired-normalization episode` for the
uniform checkpoint correction and binary flipped-action factor of one half.
This is not an exact binary-policy-gradient guarantee for free-text invalid replies.
Use `oversight_bench.gate_pilot` for the constrained binary estimator.

PR #28's sensitive checkpoint selection and `paired_both` updates are retained as
explicit experimental options. They change the estimator; they are rejected with
episode normalization rather than silently applying the wrong inclusion weights.
Replayed branches preserve the decision prefix needed for repetition detection.
Reversed seed ranges now fail rather than silently removing evaluation cases.

For new ledger consultation experiments, use owner information and the
`bounded_symmetric` reviewer. Evidence mode is a verification-substitution control.
Older defaults are retained for reproducing historical configurations. Full details,
offline commands, and the live preflight's limitations are in
[the preflight guide](workshop-preflight.md).

## Validation and report

All 588 unit tests passed locally on Python 3.13, including fake-provider training
tests, gradient identities, private-information separation, symmetric correction,
branch prefixes, normalization compatibility, and reward audits. Ruff and the
configured mypy checks pass. CI installs the experiments extra so NumPy-dependent
gate checks are exercised. No API jobs were launched for this integration.

The [report source](../reports/final-2026/report.tex) builds on the supplied midterm.
Its three figures cover calendar SFT, matched continuation contrasts, and education
through update twenty. Compact plotting evidence and source hashes are included;
raw traces remain outside Git. The report explicitly identifies historical reward
versions, the skipped ordinary updates, and remaining artifact-release work.
