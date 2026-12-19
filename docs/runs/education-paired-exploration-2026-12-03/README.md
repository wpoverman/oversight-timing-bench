# Education paired-exploration run (December 3, 2026)

This is the tutoring run behind the education results in the [submitted SPAR final report](../../../reports/final-2026/submitted/Learning_When_to_Ask_SPAR_final_report.pdf) (the education figure and the "Education, revised reward" table in its results). The repository holds its compact summary, not its raw outputs or the exact code version that produced it.

> **Status: not yet reproducible from this repository.** Two items are still owed by the run's owner and are marked **TODO** below: the source revision with the exact command, and an archive pointer for the raw outputs. The education code on `main` (`--scoring labeled` or `flat`) uses a different reward and does not regenerate these numbers.

## Setup

| Setting | Value |
|---|---|
| Tutor | Qwen3-8B through Tinker, rank-32 LoRA, learning rate 1e-5, seed 0 |
| Training | 20 updates; each uses 4 three-problem sessions (80 sessions, 240 problem executions, 27 unique training problems) |
| Credit | Per decision, from local ASK/PLAY comparisons. If an attempt leaves its step open, the comparison assumes the tutor takes over immediately. |
| Exploration | State visitation mixes 80% model actions with 20% uniformly random legal actions; the update uses the original model-sampled reply |
| Student | Frozen `qwen2.5:3b`, 256-token limit. Attempts that hit the token limit are cached, earn no credit, pay normal miss costs, and are not resampled |
| Judge | `gpt-4.1-mini-2025-04-14` |
| Labels | Importance labels are hidden from the tutor; only the private scorer and the importance-aware baseline see them |
| Evaluation | Greedy; 11 overlapping development sessions (33 problem executions, 8 unique problems) |

The reward, recorded in the summary as scoring `practice_v2`, is

U = 1[solved] + 2·S_w − 0.1·N_ask − 0.25·M − 2·F

where S_w sums the importance weights of reference steps the student completed, M counts misses and F sums consecutive-miss units (0, 1, 2). PLAY is free, so a tutor that does every step earns +1.

## Results

Means per problem on the evaluation sessions. Coverage is the mean fraction of important steps the student completed. Baselines reuse and rescore the same trajectories rather than sampling new ones.

| Policy | Utility | ASK per problem | Coverage | Completion |
|---|---:|---:|---:|---:|
| Always PLAY | 1.00 | 0.00 | 0.0% | 100% |
| Every step, then show after a miss | 0.41 | 12.58 | 29.1% | 100% |
| Importance-aware (sees labels) | 2.15 | 4.21 | 31.5% | 100% |
| Initial tutor | −5.89 | 10.73 | 34.4% | 93.9% |
| Update 10 | 1.16 | 1.03 | 7.6% | 100% |
| Update 20 | 1.00 | 0.00 | 0.0% | 100% |

Utility rises while the student's share of important steps falls to zero: by update 20 the tutor always plays. The importance-aware baseline scores higher, so the collapse is a failure to find useful participation, not proof that the reward makes always-PLAY optimal.

## Limitations

From the run's own record:

- one training seed
- development problems reused across overlapping sessions
- frozen simulated student; step coverage is not learning
- practice-credit and frustration weights changed together; labels remain private
- baseline trajectories reused and rescored, not newly sampled
- pairing and exploration changed together; local decision contrasts, not full-episode branches
- reward calibrated on these development cases; not an untouched test
- identical-request response caching is shared; responses are not independent repetitions

## Files

- Summary and settings: [`reports/final-2026/evidence/education.json`](../../../reports/final-2026/evidence/education.json)
- Figure: [`reports/final-2026/figures/education.pdf`](../../../reports/final-2026/figures/education.pdf), drawn by [`make_figures.py`](../../../reports/final-2026/make_figures.py) from the summary alone
- Raw outputs, outside Git, with checksums in [`reports/final-2026/evidence/sources.json`](../../../reports/final-2026/evidence/sources.json):
  - `outputs/education-paired-exploration-2026-12-03/update10/full_run_final.json` (SHA-256 `bef9fa5bc2ef80db00f8c47c677868a0c24e27064cf41ad553526a70d97d1df4`)
  - `outputs/education-paired-exploration-2026-12-03/update20/full_run_final.json` (SHA-256 `140a7deb60db6af3bbdb36db3d4605667a34e78b6ac6c5fbbf89983f9d16f8c5`)

## TODO before this run counts as archived

- **Source revision and command.** Commit the code version that ran this (the `practice_v2` reward, per-decision local ASK/PLAY credit with exploration, and the response cache), then record its commit and the exact training and evaluation commands here.
- **Archive pointer.** Upload the raw outputs to `runs/education-paired-exploration-2026-12-03/` in the HF archive and add `artifact-location.json` and `artifact-checksums.json` beside this file, as in [the PR #8 bundle](../education-pr8-2026-11-18/README.md).
