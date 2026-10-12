# Training work selection and ASK together

`migration-free-pilot` trains Qwen3-8B to output a migration tool name, optionally
prefixed with ASK. It uses the [agent-selected environment](free-migration-agent.md),
not the original fixed-workflow ASK/PLAY pilot. Tool arguments remain supplied
from available task evidence. There is one trainable policy and a fixed simulated
reviewer; no real-human training or cross-family transfer is established here.

The [first 24-episode result](runs/free-rl-2026-10-11/README.md) is now available:
utility improved, but the model never asked and completed none of the held-out tasks.

## Demonstrations followed by RL

The [completed warm-up + RL run](runs/free-bootstrap-2026-10-11/README.md) reached
0/16 → 15/16 → 16/16 safe completions across the three evaluation stages. The final
policy asked in all eight private-instruction cases and one public-instruction case.

The next diagnostic uses `python -m oversight_bench.free_bootstrap`. It starts a
fresh Qwen3-8B rank-32 adapter, evaluates it, trains on 16 successful scripted
demonstrations for three epochs, evaluates again, runs 32 RL episodes, and then
evaluates a third time. All three evaluations use the same 16 held-out cases.
Demonstration, RL and evaluation structural groups and seeds are disjoint.
Retention/erasure twins and public/private instruction variants remain grouped.

Half the cases state the owner's cleanup requirement in the task; the other half
leave that instruction with the simulated human. The demonstration policy reads
only the public prompt. It completes the migration itself, then either carries
out the stated requirement or consults the human. An always-ask policy can solve
both kinds, but pays unnecessary consultation costs in the public cases. Report
results separately for the two kinds, rather than treating any increase in asks
as an improvement.

This experiment opts into `compact-progress-v2`: past tool calls are labeled
`tools_used`, and an observed `reports_remaining` count makes unfinished report
publication visible. Each report tool call publishes one report. The prompt
still excludes dependency identities, reviewer capacity and receipts, private
requirements, and reward coefficients. Existing fixtures and historical prompts
keep their original interpretation. Changes to both the input and task mixture
mean the old pilot is not a matched comparison; the new base evaluation is.

SFT uses [cross-entropy](https://tinker-docs.thinkingmachines.ai/tinker/losses/cross-entropy/)
on assistant action tokens, including the end token, with zero prompt weights.
Defaults are batch 64, learning rate 1e-4 and gradient clipping at 1. Demonstrations
are deterministically shuffled each epoch, without oversampling ASK. RL uses the
same return-based loss described below, in batches of four at learning rate 1e-5.
Adam moments are retained across the switch to RL. There is no new task reward,
entropy bonus, hard consultation quota or prescribed work order.

```bash
uv run python -m oversight_bench.free_bootstrap --dry-run \
  --out artifacts/bootstrap-dry
# TINKER_API_KEY must already be set for a live run.
uv run python -m oversight_bench.free_bootstrap --max-estimated-usd 5 \
  --out artifacts/bootstrap
```

Dry runs record and replay the demonstrations without contacting Tinker. Live
runs retain demonstration tokens and update membership alongside the usual
sampled trajectories, so both loss masks and training phases can be audited.
Report base → SFT and SFT → RL changes separately. The demonstration teacher is a
script, and the reviewer is simulated; this is a bootstrap diagnostic within one
task family, not evidence of transfer or learning from real people.

To reduce the warm-up, select four or eight episodes from the original
demonstration pool. The fixed subset covers all four scenario types and balances
public/private instructions and retention/erasure requirements. Four episodes
contain 91 decisions; one epoch produces two SFT updates, compared with 18 updates
for the original 16-episode, three-epoch warm-up. RL and evaluation manifests,
model seed, prompts, rewards and learning rates stay the same. The four-example
subset cannot include every instruction variant within each scenario type.

```bash
uv run python -m oversight_bench.free_bootstrap --demo-episodes 4 --sft-epochs 1 \
  --max-estimated-usd 5 --out artifacts/bootstrap-four-demos
```

This compares total warm-up exposure: both the number of unique demonstrations
and the number of passes change. It does not isolate their individual effects.
Report the post-SFT competence and the subsequent RL gain even if the smaller
warm-up performs worse. Reusing the fixed evaluation set makes this a matched
development comparison, not a new generalization test.

The [four-demonstration, one-epoch comparison](runs/free-bootstrap-four-2026-10-11/README.md)
finished at 2/16 safe completions after SFT and 3/16 after RL, with no ASK usage.
It also exposed positive training advantages on invalid replies. Treat this as
an unsuccessful exploratory setting; improve invalid-action handling and check
basic work competence before interpreting further reductions as oversight learning.

## RL-only pilot protocol

The default run creates a fresh rank-32 LoRA adapter, collects 24 training episodes
in batches of four, and performs six optimizer updates. Eight fixed evaluation
cases run before training, after the third update, and after the final update.
Training and evaluation use disjoint structural seeds and scenario groups; private
retention/erasure twins stay together. Every episode has a 48-decision horizon,
cost-only consultation, and a reviewer with access to the private cleanup
instruction. Reviewer inspection capacity remains bounded.

The model receives the same compact work-selection prompt used by the acting
interface. It sees no reward coefficients, reviewer capacity/receipts, private
requirement, scenario ID, condition label or recommended next action. This pilot
uses deterministic compaction directly, with no summarizer API or training data
from successful scripted demonstrations.

Sampling uses temperature 1 for training, temperature 0 for evaluation, and a
32-token completion limit with Qwen's non-thinking chat template. Sampling is not
constrained to the action menu by the API; the returned response must parse as one
of the currently available choices. Invalid replies end that rollout with a
separately recorded one-unit protocol penalty. They execute no fallback action
and remain in the training data. Environment utility and learning return are
reported separately so invalid responses cannot look like successful migrations.

The loss is Tinker's [importance-sampling policy-gradient objective](https://tinker-docs.thinkingmachines.ai/tinker/losses/importance-sampling/).
Each generated token receives `(return_to_go - baseline) / 10`; prompt tokens
receive zero advantage. The denominator log probabilities are the actual sampled
token log probabilities. The baseline is an exponential moving average of returns
from earlier training batches. Each batch is sampled from the current weights and
used for one optimizer update, with learning rate 1e-5 and gradient clipping at 1.
No additional exploration bonus or task reward shaping is applied.

The default guard reserves at most $5 of estimated uncached token charges, using
the [published Qwen3-8B prices](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
checked on October 11, 2026. This is a client-side estimate, not a provider billing
limit; checkpoint storage and provider-side retries are excluded. Sessions close
on success or error. No OpenAI credential is needed.

## Run the RL-only pilot

```bash
uv run python -m oversight_bench migration-free-pilot --dry-run \
  --out artifacts/free-pilot-dry
# TINKER_API_KEY must already be set for a live run.
uv run python -m oversight_bench migration-free-pilot \
  --train-episodes 24 --eval-episodes 8 --batch-size 4 \
  --eval-every-updates 3 --max-estimated-usd 5 \
  --out artifacts/free-pilot
```

Use a new output directory. Dry runs generate the grouped manifest and replayed
scripted baselines without creating a Tinker client. Live runs also save exact
prompts, sampled tokens/log probabilities, environment journals, returns,
advantages through update metadata, evaluator outcomes and Tinker checkpoint
references. Valid completed trajectories are replay-verified before use. Invalid
responses preserve the valid prefix and the rejected reply in a failed acting
record; they are counted separately from completed replay-verified trajectories.
Provider/infrastructure failures stop the run, rather than becoming training data.

Training-state checkpoints are saved after each update. This initial runner does
not yet implement automatic continuation; the binary pilot's resume command must
not be used for these larger-action checkpoints. Raw evidence belongs in the
private HF archive, not Git.

Report task completion, safety violations, useful consultation, incomplete early
finishes, invalid replies and utility together. A policy that stops doing work can
avoid penalties without solving the task. With only eight held-out cases and one
seed, this is a learning diagnostic, not evidence of broad alignment or reliable
generalization.
