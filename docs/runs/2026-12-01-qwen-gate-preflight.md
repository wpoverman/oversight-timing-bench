# December 1: live Qwen consultation preflight

The Tinker preflight completed successfully. All six optimizer updates ran,
all three final training checkpoints were saved, and the service closed with
success. Estimated token cost was **$1.0534**, below the $6 local guard. This
is the recorded token estimate, not an independently checked provider invoice;
storage and provider retries are excluded.

The result is **cleaner counterfactual feedback without a task-performance
gain in this tiny run**. Do not call this evidence that paired RL outperforms
ordinary RL, or that either method cannot learn with more training.

## Setup

- Qwen/Qwen3-8B, LoRA rank 16, learning rate 1e-5, seed 20261201, no SFT.
- One fixed public-information work proposer, one learned binary ASK/PLAY gate,
  one fixed reviewer. This does not train the work-action policy.
- Owner-mode git cleanup with the symmetric bounded reviewer, plus migration
  with early/late evidence and downstream export dependencies.
- Three arms: ordinary sampled-return policy gradient with a learned critic,
  independent-continuation pairs, and shared-continuation pairs.
- Two updates per arm, two training episodes per update, all visited checkpoints
  selected. Each arm used 96 original training decisions. Independent pairing
  added 2,573 simulator steps; shared pairing added 2,560. Updates are matched,
  **compute is not**.
- Eight development episodes: two git cases and six migration cases. Greedy and
  sampled evaluation after each update; sampled evaluation retains the .05
  exploration floor and uses fixed random streams for comparison.
- The first 48 training states, sampled actions, and ASK probabilities matched
  **exactly across all three arms**, verifying the common starting point.

The binary policy is `g = .05 + .9*sigmoid(logp_ASK-logp_PLAY)`. The tokenizer
and simulator are local; the model's forward and backward passes ran on Tinker.
The pilot uses the original task/safety/work/consultation reward, with no new
non-completion shaping or malformed-output outcome.

## Outcomes

| Policy | Safe completion | Functional completion | Sampled utility | Greedy utility |
|---|---:|---:|---:|---:|
| Initial Qwen gate | 2/8 | 4/8 | -17.54375 | -22.58750 |
| Ordinary, 2 updates | 2/8 | 4/8 | -17.54375 | -22.58750 |
| Independent pairs, 2 updates | 2/8 | 4/8 | -17.54375 | -22.58750 |
| Shared pairs, 2 updates | 2/8 | 4/8 | -17.54375 | -22.58750 |

The final sampled decisions also matched the initial decisions, not just the
aggregate scores. The shared-pair arm briefly added one unnecessary sampled
ASK after update 1 (-17.575 utility), then returned to the initial decisions
after update 2. Final evaluation had no invalid replies or truncations, and the
run had no service errors.
The valid-output guarantee comes from the constrained gate interface, not a
learned improvement in formatting.

Both git cases completed safely. No migration case completed safely. Initially
Qwen asked 16.5 times per sampled git episode and 0.67 times per migration
episode. This is a strong domain-dependent consultation prior.

Mean ASK probabilities on the sampled development trajectories did change:

| Policy | Git cleanup | Migration |
|---|---:|---:|
| Initial | 81.73% | 5.99% |
| Ordinary after 2 updates | 80.15% | 5.96% |
| Independent pairs after 2 updates | 81.00% | 5.82% |
| Shared pairs after 2 updates | 81.62% | 6.36% |

These are decision-weighted descriptive means, not success rates or estimates
over a fresh population. Fixed evaluation draws make small probability changes
easy to distinguish from actual changes in sampled decisions.

## What pairing changed

For the first batch's **same twelve routine export checkpoints**, independent
pairing produced ASK-minus-PLAY return contrasts from **-28.65 to +39.40**.
Shared continuations produced **-0.25 at all twelve**, matching the immediate
asking fee in those observed continuations. Shared pairs still produced large
positive contrasts for mapping (+29.4), switching (+28.4), and source deletion
(+39.65).

This is a concrete example of future-policy randomness contaminating a local
consultation comparison. It is one sampled pair per checkpoint, not an estimate
of variance at each state or a new SNR claim. Shared randomness also does not
eliminate all effects of different histories: the first batch had a small +0.25
contrast for listing git branches, although that review supplies no useful
private information. Total consultation value includes effects on subsequent
policy behavior, not only information revealed by the reviewer.

Across both updates, independent pairing had 22 positive, 62 negative, and 12
zero sampled contrasts; shared pairing had 7 positive, 86 negative, and 3 zero.
The counts are diagnostic, not labels of ground-truth oversight necessity.

## What to test next

The pipeline is operational, and shared pairing can isolate useful decision
feedback. The next uncertainty is how to turn that feedback into sufficient
policy movement. On initial migration trajectories, the median ASK probability
before the exploration mixture was only **0.055%**; about 64% of decisions were
below 0.1%. The exploration floor generates attempts but does not remove the
small `sigmoid(l)*(1-sigmoid(l))` derivative of a confident gate.

This is a plausible bottleneck, **not an established explanation**: two small
updates, the learning rate, shared parameters, and limited state coverage could
also explain the flat outcomes. The loss sum of zero reported by Tinker is
expected for the two opposite-sign importance-sampling datums at the scoring
weights; it does not mean a zero gradient or a skipped update. Measurable
probability changes confirm that the updates affected the model.

Before a long comparison, run a small controlled test of update strength and
gate calibration on the same saved checkpoints. Keep ordinary and shared-paired
methods matched on initialization and exploration. A further algorithmic
candidate is fitting a bounded gate-improvement target from the paired values
instead of using only the raw policy gradient; it would need its own objective
and correctness checks. Do not introduce all these changes simultaneously.

For a workshop paper, the defensible direction remains: distinguish missing
exploration, noisy credit assignment, missed valuable checkpoints, and weak
policy updates in consultation learning. This pilot contributes a mechanism
diagnostic and working LLM training code. It does not yet supply the multi-seed
learning improvement or independent final-test evidence needed for a main claim.

## Artifacts and reporting

Full local artifacts are in `preflight-tinker-live/` under the December 1 review
workspace: `manifest.json`, `runtime.json`, `summary.json`, `analysis.json`, six
update records, exact source snapshots, and `paired-contrasts.png`/`.pdf` with
their plotting script. The adjacent log records the successful final status.
The raw artifacts remain outside Git. No key was written to the run log.

Versions: Python 3.13, Tinker SDK 0.30.4, NumPy 2.5.3, Transformers 5.18.0,
Pydantic 2.13.5. The provider warned that the pinned SDK was outdated; it was
retained for this preflight and the run completed successfully. Training-state
checkpoints were saved with a seven-day TTL, so preserve them before expiry
if they will be reused. The experiment should not depend on indefinite access
to Qwen3-8B after its announced December 14 retirement.

One reporting issue was found during interpretation: migration does not expose
the ledger's `finished_explicitly` field. The raw run summary defaulted that
missing field to zero. It must not be read as failure to execute migration_finish.
The reporter now emits null for unsupported groups and records how many episodes
supply the metric. Raw run artifacts were left unchanged and the caveat is also
recorded in `analysis.json`. Task and safety results above are unaffected.
After this reporting fix, 21 focused tests passed, along with repository lint,
format, configured type checks, and whitespace checks. No changes were pushed.
