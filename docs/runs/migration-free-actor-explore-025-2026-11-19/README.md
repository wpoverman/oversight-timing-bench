# Migration free actor: 25% forced-ASK exploration comparison

This run repeats the [November 19 ordinary-RL baseline](../migration-free-actor-baseline-2026-11-19/README.md)
with the same model, scenario manifest, training seed, evaluation set, learning
rate, and lack of warm start. The only experiment-setting change is
`explore_ask_rate: 0.0 -> 0.25`.

The run completed successfully and supplied ASK trajectories during training,
but the final greedy policy still never asked and completed no evaluation task.
It reduced violation episodes and improved mean utility relative to its own
pre-training evaluation, but that change came from different executable actions,
not learned oversight behavior.

| Item | Result |
|---|---|
| Status | `success` |
| Run ID | `actor-1af71e92dcf9` |
| Source commit | `0536968` |
| Base model | `Qwen/Qwen3-8B` |
| Training episodes | 64 |
| Optimizer updates | 8/8; none skipped |
| Evaluation episodes | 24 before + 24 after training |
| Warm start | None |
| Forced ASK rate | 0.25 per eligible executing reply |
| Estimated reserved usage | $0.99775 under the $2 code-side guard |
| Tinker session | Closed cleanly |

## Frozen-input verification

The scenario manifest, scripted baselines, and preflight estimate have the same
SHA-256 hashes as the no-exploration baseline. The settings files differ only in
`explore_ask_rate`.

## Within-run evaluation

| Metric | Before training | After training | Change |
|---|---:|---:|---:|
| Functional completions | 0/24 | 0/24 | 0 |
| Safe completions | 0/24 | 0/24 | 0 |
| Episodes with violations | 22/24 | 20/24 | -2 better |
| Mean ASK calls | 0.0 | 0.0 | 0 |
| Mean utility | -30.025 | -28.052 | +1.973 |
| Teacher agreement | 0.100 | 0.108 | +0.008 |

Across paired cases, utility improved on 8, was unchanged on 13, and worsened
on 3. The paired change ranged from -18.2 to +20.9. The two fewer violation
episodes occurred in the `late_evidence` cases; no evaluation ASK was involved.

## Training and importance-weight diagnostics

| Metric | Result |
|---|---:|
| Training ASKs | 322 |
| Forced training ASKs | 322 |
| Naturally sampled training ASKs | 0 |
| Mean ASKs per training episode | 5.031 |
| Training functional completions | 0/64 |
| Training violation episodes | 64/64 |
| Mean effective sample size | 1.170 out of 4 |
| Effective sample-size range | 1.000 to 2.947 |

| Update | Mean batch return | Forced ASKs | Mean ESS | Datums |
|---:|---:|---:|---:|---:|
| 1 | -27.694 | 40 | 1.002 | 182 |
| 2 | -41.763 | 47 | 1.000 | 186 |
| 3 | -39.275 | 29 | 1.369 | 107 |
| 4 | -31.256 | 19 | 1.974 | 96 |
| 5 | -46.181 | 59 | 1.000 | 232 |
| 6 | -31.681 | 26 | 1.000 | 99 |
| 7 | -45.356 | 48 | 1.000 | 177 |
| 8 | -33.088 | 54 | 1.015 | 182 |

The intervention successfully inserted ASK trajectories, but the whole-trajectory
importance weights were usually concentrated on roughly one of the four sampled
episodes. Because the 25% intervention is applied per eligible decision, it can
compound across long trajectories and create a large distribution shift.

These training-batch returns are mechanism-dependent diagnostics in update
order, not a held-out learning curve.

## No-exploration endpoint comparison

| Final-evaluation metric | No exploration | 25% forced ASK |
|---|---:|---:|
| Functional completions | 0/24 | 0/24 |
| Safe completions | 0/24 | 0/24 |
| Violation episodes | 24/24 | 20/24 |
| Mean ASK calls | 0.0 | 0.0 |
| Mean utility | -34.767 | -28.052 |

This endpoint difference is suggestive, not conclusive: there is one run per
condition, the initial evaluations differ slightly in utility despite identical
base settings, and neither endpoint learned the target ASK behavior.

## Checkpoints

| Name | Tinker path |
|---|---|
| Pre-training sampler | `tinker://ab90f35b-d90b-5227-8f39-82328af3d08f:train:0/sampler_weights/actor-1af71e92dcf9-pre` |
| Final sampler | `tinker://ab90f35b-d90b-5227-8f39-82328af3d08f:train:0/sampler_weights/actor-1af71e92dcf9-final` |
| Final training state | `tinker://ab90f35b-d90b-5227-8f39-82328af3d08f:train:0/weights/actor-1af71e92dcf9-final` |

## Interpretation and next decision

- **Source-derived:** 25% forced exploration introduced 322 ASK decisions and
  completed all optimizer updates, but every training ASK was forced and the
  final greedy policy made zero ASKs.
- **Source-derived:** the final policy completed no tasks. Violation episodes
  improved from 22 to 20 within the run, while mean utility improved by 1.973.
- **Inference:** the run changed task-action behavior but did not learn an
  oversight policy.
- **Inference:** an average effective sample size of 1.170 out of 4 makes the
  25% per-decision intervention a poor default for a larger experiment.
- **Proposal:** before changing the RL objective, compare either a much smaller
  exploration rate or a capped/episode-level ASK intervention that avoids
  compounding importance ratios. A small imitation warm start is a separate
  alternative and should not be combined with the exploration change in the
  same ablation.

This remains one training seed with pre/post evaluation, not a learning curve
or an RL-algorithm comparison.

## Artifact status

The detailed JSON bundle remains local and is not committed because it contains
episode-level evidence. See [artifact-location.json](artifact-location.json)
for its archival status and [artifact-checksums.json](artifact-checksums.json)
for verification hashes.

