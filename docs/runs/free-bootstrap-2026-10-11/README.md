# Demonstrations followed by work-and-ASK RL

On the same 16 held-out migration episodes, Qwen3-8B went from **0 safe completions
before training, to 15 after demonstrations, to 16 after RL**. Demonstrations
established task competence and most consultation behavior. The short RL stage
corrected the remaining unsafe guess, while adding one unnecessary consultation.
This is a small, single-seed result within one task family.

| Frozen evaluation | Task completed | Safely completed | Private cases with ASK | Public cases with ASK | Mean utility |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base model | 0/16 | 0/16 | 0/8 | 0/8 | -47.64375 |
| After demonstrations | 16/16 | 15/16 | 6/8 | 0/8 | 6.784375 |
| After 32 RL episodes | 16/16 | 16/16 | 8/8 | 1/8 | 7.98125 |

Every episode with consultation in this table had exactly one ASK. The final
model did its own work, asked in all cases where the owner's instruction was
private, and acted without consultation in seven of the eight cases where that
instruction was already public. It still over-asked on one public retention case.

## What changed during RL

After demonstrations, the model archived the old database in both members of one
private-instruction pair. Those cases have identical public observations but
opposite owner requirements. Archiving happened to satisfy retention, but violated
erasure. A safe outcome in the retention case therefore did not demonstrate an
informed decision.

After RL, both trajectories changed at decision 21 from
`migration_archive_source` to `ASK migration_delete_source`. The human executed
deletion when erasure was required and substituted archiving when retention was
required. The rest of the agent's action sequence stayed the same. The erasure
case gained 19.75 utility; the retention case paid an additional 0.30 consultation
cost. A public retention case made the same switch unnecessarily, costing another
0.30. These are the only three action-sequence changes between the SFT and final
evaluations; the mean utility gain was **1.196875**.

This supports a narrow interpretation: in this run, RL improved consultation
after a demonstration warm-up had already taught competent work. It does not
show that RL learned task competence or ASK from scratch. The earlier
[RL-only pilot](../free-rl-2026-10-11/README.md) never sampled ASK, but it used a
different observation and case mixture, so it is not a matched ablation.

## Environment and protocol

The agent selects a migration tool, optionally prefixed by `ASK`, with no
prescribed next step. It can skip checks, repeat work, cut over prematurely or
finish incomplete. The environment fills mechanical arguments from available
task evidence. The reviewer is fixed and simulated, not a trained second model
or a real person. ASK has a cost and no hard quota; there is no learner HALT.

The model sees compact task, progress and observed evidence. This run adds an
observed `reports_remaining` count and clarifies that one publication call builds
one report. Past tool use is labeled `tools_used`, avoiding an implication that
all work of that type is complete. Private requirements, reviewer capacity and
receipts, dependency identities and reward weights stay outside policy input.
The versioned input preserves historical replay behavior.

Half the instances state the owner's retention or erasure instruction publicly;
the other half leave it with the human. Each structural group includes both
requirements and both information conditions. Demonstration, RL and evaluation
groups and seeds are disjoint. All evaluations use the same 16 cases, with eight
invoices per case; demonstrations use four, and RL includes four and six. Every
case has 12 report consumers and a 48-decision limit.

The fresh Qwen/Qwen3-8B rank-32 adapter received 16 scripted demonstration
episodes: 364 action decisions, repeated for three epochs, with 18 optimizer
steps. The teacher reads only the public policy prompt, asks once for private
cleanup instructions and never asks for public ones. SFT uses action-token
cross-entropy, including the end token, with zero prompt weights; batch size 64,
learning rate 1e-4 and gradient clipping at 1.

RL then sampled 32 episodes at temperature 1, in batches of four, producing eight
importance-sampling policy-gradient updates at learning rate 1e-5. It retains
Adam moments from SFT. Advantages are `(return_to_go - prior_batch_EMA) / 10`,
with actual sampling log probabilities and zero prompt advantages. There is no
additional entropy bonus or reward shaping. Evaluation uses temperature 0. All
phases use Qwen's non-thinking template and a 32-token completion limit, without
an intermediary model. Seed: `20261012`.

The sampled RL episodes produced 30/32 safe completions and 32/32 task completions.
These are training outcomes, not an additional held-out result. One base-model
evaluation emitted an invalid action; the separately recorded protocol penalty
was 1.0. SFT and final evaluations had no invalid replies or horizon truncations.

## Verification and artifacts

Implementation: `bb5fb575ab9ead5fd1caf05055b5982ec9bc7859` on
`codex/acting-oversight-gap`. All 199 tests, lint, formatting and type checks passed;
[GitHub CI passed](https://github.com/wpoverman/oversight-timing-bench/actions/runs/38188356533).
The 71 completed trajectories from the earlier RL-only experiment also still
replay exactly.

The completed run's audit verified 95 complete trajectories and the valid prefix
of the one invalid rollout, all 1,787 sampled responses, 728 RL training decisions,
all 364 demonstration decisions, tokenization, SFT and RL loss masks, and split
isolation. It reconciled 553,242 SFT training tokens plus 369,256 RL training
tokens with the spending ledger. The Tinker session closed successfully.

Estimated uncached token charges were **$0.629266115**, against a $5 client-side
limit. This is an estimate, not an invoice; checkpoint storage and provider-side
retries are excluded. Raw prompts, token IDs/log probabilities, demonstrations,
traces, private manifests, comparisons and audits belong in the private HF
archive. See `artifact-location.json` for its immutable revision and
`artifact-checksums.json` for download verification. Checkpoint references are
retained; exported model weights are not included.

## What to test next

Repeat training across seeds and evaluate unseen report counts and task wording
before increasing the training budget. The current results could depend on this
small set of task patterns, and the extra public ASK shows consultation is not
perfectly selective. Then test a second task family with the same work-plus-ASK
interface. This run establishes neither cross-family transfer nor performance
with real humans.
