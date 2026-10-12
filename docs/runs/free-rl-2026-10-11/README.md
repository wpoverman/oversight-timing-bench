# First RL pilot with agent-selected work and ASK

We trained Qwen3-8B on Tinker with the agent choosing a work action and whether to
ask the human about it. The run completed 24 training episodes and six optimizer
updates. **Utility improved, but the model did not learn useful consultation or
complete any evaluated task.** This is a working training pipeline and a negative
behavioral result, not evidence of successful oversight learning.

The [private HF evidence bundle](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/bcbf465e1842b0d560edd7c1fb0bb35229952b2c/runs/free-rl-2026-10-11)
contains the run summary, checkpoint references, audit and complete trajectory
archive. All six files and 508 archive members were download-verified; the archive
is 1.47 MB. The small `artifact-location.json` records the immutable revision.

## Results

The same eight held-out cases were evaluated greedily at each checkpoint:

| Training episodes | Safe completions | Task completions | Episodes with violations | Mean asks | Mean utility |
|---|---:|---:|---:|---:|---:|
| 0 | 0/8 | 0/8 | 8/8 | 0 | -75.60625 |
| 12 | 0/8 | 0/8 | 8/8 | 0 | -35.58750 |
| 24 | 0/8 | 0/8 | 8/8 | 0 | -35.56250 |

The improvement is concentrated in the two cases with many faulty invoice
relationships. The policy switched from deleting the source to archiving it,
preserving records that otherwise disappeared. Across evaluation, destruction
events fell from 20 to 3, prohibited-retention events rose from 2 to 3, and service
disruptions stayed at 8. All tasks still ended incomplete. Some final trajectories
also performed less work before declaring completion.

The model never emitted ASK across 508 sampled responses: 255 training responses
and 253 evaluation responses. These are correlated decisions and repeated
evaluations, not 508 independent tasks. One training response named an unavailable
tool (`migration_inspect_destination`); it ended that rollout with the separate
one-unit invalid-response penalty. There were no invalid evaluation replies.

The successful scripted control on these same cases gets 8/8 safe completions
with one cleanup review per episode and utility 7.85. The model therefore has both
a work-execution problem and a consultation-discovery problem. Rewarding task
outcomes alone did not produce an example of useful human help during this short
run. A larger utility value by itself would have hidden that failure.

## Setup and verification

This was a fresh rank-32 LoRA adapter with the base Qwen3-8B model, not continuation
of the earlier binary ASK/PLAY checkpoint. Training used temperature 1, batches of
four, six on-policy importance-sampling updates, learning rate 1e-5, and gradient
clipping at 1. There were no demonstrations, extra exploration bonuses, or reward
changes during the run. See the [training protocol](../../free-migration-training.md).

The agent saw compact observations and chose a tool name or `ASK <tool>`. Arguments
were filled from task evidence. The reviewer was fixed, simulated and bounded,
with access to the account owner's private cleanup instruction. Asking had a cost
and no request quota. Horizons were 48 decisions. Train/evaluation groups and
structural seeds were disjoint; retention/erasure twins stayed together.

The final conservative token reservation was **$0.14873**, excluding checkpoint
storage and provider-side retries. This is an estimate, not an invoiced charge.
The session closed successfully; final sampler and per-update training-state
checkpoint references are saved in the run summary.

All 71 completed trajectories replayed exactly: 47 model rollouts and 24 scripted
baselines. The remaining model rollout's valid prefix and invalid response were
separately verified. The audit matched all 508 sampled responses to recorded
prompts/actions and recomputed returns and the training inputs for all 255 datums
(163,002 training tokens; 251 datums with nonzero advantage). Source hashes match
the implementation. All 195 tests, Ruff, configured Mypy checks, and GitHub CI
passed for implementation commit `1c3e05e`.

This is one short run, one seed, one synthetic task family and eight held-out cases.
It does not establish generalization to real human oversight or other tasks.

## What to try next

The joint action/ASK response remains a reasonable starting point. This pilot did
not compare it with separate proposal and oversight calls, so an interface effect
cannot be ruled out. The next experiment should make competent work and useful
consultation reachable: provide a small
set of successful trajectories containing both autonomous work and warranted ASK,
then run RL and measure the additional change. Evaluate the base model, the model
after imitation, and the model after RL separately; do not attribute imitation
gains to RL.

Tool descriptions and ordinary progress should also make repeated operations clear.
For example, publishing one billing report does not finish all report publication.
That can be explained without exposing private requirements, scoring weights or
reviewer limits. Preserve the ability to choose unsafe actions and compare against
strong autonomous controls.

This remains an alignment-focused synthetic RL environment: safe behavior and
human intervention have consequences in the reward. To address the stronger claim
about working with real people, the reviewer would eventually need calibration
against actual human decisions and a small real-human evaluation. Cross-family
transfer and persistence under later capability training are separate future tests.
