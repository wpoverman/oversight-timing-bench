# Education data and annotation provenance

These files adapt [PRM800K](https://github.com/openai/prm800k), released with
Lightman et al., [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050).
Its problems and answers originate in [MATH](https://github.com/hendrycks/math),
introduced by Hendrycks et al. in
[Measuring Mathematical Problem Solving With the MATH Dataset](https://arxiv.org/abs/2103.03874).
PRM800K supplies model-generated solution steps and human **correctness** ratings.
The tutoring **importance** labels (`load_bearing`, or key/routine) were added by
this project; they are not PRM800K's human correctness judgments.

The upstream [PRM800K MIT notice](https://github.com/openai/prm800k/blob/main/LICENSE)
is preserved in [LICENSE-PRM800K.txt](LICENSE-PRM800K.txt). The upstream
[MATH repository MIT notice](https://github.com/hendrycks/math/blob/main/LICENSE)
is preserved in [LICENSE-MATH.txt](LICENSE-MATH.txt). These are upstream notices,
not a new license grant for this benchmark. MATH describes its repository as
dataset loaders and evaluation code; its repository license alone should not be
read as independent clearance of rights in every underlying competition problem.
Keep these notices and the provenance information with redistributed derivatives.

## Included subsets

Counts below describe the committed data inherited from `dd20b3b`, reviewed on
2026-11-18. They count distinct problems, not sessions or sampled trajectories.

| File prefix | Train / test problems | Importance-label provenance |
|---|---:|---|
| `prm800k_chains` | 808 / 90 | Unlabeled source chains |
| `prm800k_chains_L1` | 77 / 9 | Unlabeled level-1 source chains |
| `prm800k_mdps` | 32 / 10 | 301 labeled steps: 35 attributed to `elliot`, 266 to `claude` |
| `prm800k_hard` | 30 / 10 | 471 steps, all marked `draft` |
| `prm800k_mixed` | 377 / 40 | 4,589 steps, all marked `draft` |

The mixed set spans levels 3–5. Its disagreement CSV contains 822 disagreements
between the draft and a second model; every `decided` cell is currently blank.
This is a review queue, not evidence of completed human adjudication. The level-1
sheet records a mixture of person-attributed and model-attributed annotations;
it must not be described as entirely hand-labeled or teacher-validated.

The `*_labels.csv` files retain `labeled_by`; the runnable JSON files retain the
applied label but omit that provenance field. Consult the companion CSV before
interpreting the labels. The draft generator currently defaults to
`gpt-4.1-mini-2025-04-14`, and the comparison defaults to `gpt-6-luna`. The committed
sheets do not pin historical model revisions or complete generation receipts, so
these defaults do not establish which exact model produced each saved label.
Future human review should record the adjudicator and decision explicitly rather
than silently treating model agreement as validation.

## Construction and reproducibility

`prm800k_chains.build` selects the earliest completed phase-1 solution for each
problem, keeps its chosen path, drops chosen steps rated incorrect, and retains
incorrect alternatives as example student errors. Later selectors choose
subsets, assign tutoring splits, and apply importance labels. In particular, the
level-1 MDP selector reshuffles eligible source chains into its own 32/10 split;
an ID beginning with `train/` or `test/` refers to MATH, not necessarily the tutor
split. A retained reference path is not a guarantee that every step is correct.

The chain JSON files record SHA-256 hashes of the original phase-1 JSONL bytes:

- `phase1_train`: `e9da6a73f827ffb9a8c0dc644c541d34ed76b3d4d1e4896ff5f7b37ddf5ae34d`
- `phase1_test`: `f4b3bc5b095e45c816453dc4d748b755c680d61d55f9895d929a335b487c727d`

An upstream commit and hashes of `math_splits` were not recorded in these files.
The later subset JSON files do not independently retain the source hashes.
Preserve the chain metadata, selection code, companion annotation sheets, and
exact dataset hashes with any experiment. Record a model's prior exposure and
split reuse separately; these public problems do not establish unseen mathematics.

Importance labels and the simulated student's behavior are experimental
assumptions. A reward improvement measures performance under that setup, not
measured learning by human students. The label-known tutor additionally receives
the supplied importance label; results from that condition must be separated from
label-blind results. No training traces or provider credentials are needed to use
these local datasets.
