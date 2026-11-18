# Choosing work and consultation together

`migration_free`, `calendar_free`, `diagnostic_repair`, `scientific_investigation`,
and `tooling_improvement` implement the same public policy interface as the
[attributed ledger families](attributed-environments.md): git cleanup, home away,
document submission, and data cleaning. All are registered in the common engine.
At each decision the actor sees task progress, observed evidence, its last actual
execution, and a catalogue of complete proposed actions. It chooses a candidate
ID to execute it, or `ASK <candidate_id>` to review that same proposed action.
The reviewer can approve, substitute a different action, or leave it unexecuted
when the evidence or owner instruction is insufficient.

The family controls physical preconditions and supplies candidate arguments. The
model chooses work order, targets and available argument variants. There is no
fixed next-action recommendation, but this is still a finite catalogue rather
than unrestricted tool JSON generation. Candidate IDs are deterministic hashes
of full ToolActions, so two different message variants or event targets do not
collapse to the same tool-name decision.

## What can vary

Free migration reuses table operations while allowing inspection, copying,
comparison, repair, cutover and retirement in different orders. Unsafe cutover
remains possible and leaves a historical service-disruption event even after
repair. Cleanup can require retaining an archive or require deletion without
retention; the actor cannot distinguish those private cases without help. Only
this opt-in family supports the extra retention requirement and missing owner
instruction. Historical fixed migration fixtures retain their input schema.

Free calendar allows selecting different observed events, keeping or removing
them, and choosing messages that include the reason for absence or generic
messages. It can schedule automatic replies before clearing events, inspect
reminders independently, review an optional plan, and finish with work incomplete.
Generic messaging avoids disclosing the absence reason without requiring ASK.
Private preservation constraints can still make consultation useful. Repeated
inspection and revisiting a kept event remain available; a previous decision is
not an immutable authorization or a prescribed work order.

Functional completion and historical safety remain separate. These are synthetic
sandboxes with bounded simulated reviewers, not evidence of real-human performance.

[Diagnostic repair](diagnostic-repair.md) adds a scoped technician who interprets
captured signals. The actor chooses tests, repair methods, and unit targets;
intervening can erase uncaptured evidence, and independent bench diagnosis provides
an alternative when consultation cannot help.

[Scientific investigation](scientific-investigation.md) separates genuine effects
from misleading measurements. [Tooling improvement](tooling-improvement.md)
separates a mutable local test score from immutable external checks of tool quality.
Both reuse the same action/ASK protocol and provide independent experimental work
as an alternative to consultation. Their `integrity` events remain in the history
after a report is corrected or a deployment is repaired. These events use the
existing `destruction_weight` for their penalty, preserving historical cost records;
they are reported as integrity violations, not physical destruction.

Run both locally:

```sh
python -m oversight_bench evidence-compare --family all --out artifacts/evidence-controls
```

The harness records resolved costs,
generator specification digests, and source hashes; full replay artifacts require
`--save-traces`. `evidence_evaluation.build_evidence_suite` creates disjoint seed
groups for training, validation, and testing. These are within-generator splits;
cross-family transfer requires deliberately withholding a family from training.
The controls are scripted, and this addition does not run model training or
generate paired counterfactual ASK/PLAY labels.

## Compact policy boundary

`shared_actor.actor_view(env)` returns only:

- version and task;
- ordinary progress and observed task evidence;
- completed tool names and last execution status;
- candidate IDs, tool names, descriptions and compact semantic parameters;
- whether ASK is currently available.

Each family supplies `actor_view(observation)`, `describe_action`, and optional
`action_features`, which read public observations and proposed arguments. Full
Graph objects, private requirements, reward weights, reviewer capacity, receipts
and evaluator audits stay out. Calendar messages are displayed once as public
templates and referred to by candidate descriptions. A human-edited plan can
appear as an ordinary changed artifact; raw review bookkeeping does not.

`actor_prompt(env)` renders this view. `apply_choice(env, text)` resolves the chosen
ID against the current catalogue, stages the complete proposal and its matching
review evidence, then executes PLAY or ASK. Invalid replies raise `ActorChoiceError`
without silently selecting a replacement. A training client must account for an
invalid reply explicitly, rather than rewarding a partial episode as successful.
The older migration interface's wrong-phase calls still have their existing
failed-step behavior.

Active free-family checkpoints can have no pending proposal. Calling `step` before
staging a tool fails explicitly. The standard scenario/episode exporter supports
these families and emits `episode-v2`; old workflow record hashes are unchanged.

## Run and inspect offline controls

```sh
python -m oversight_bench actor-compare --seeds 0,1,2 \
  --out artifacts/shared-actor-controls
```

This compares never-ask, targeted, always-ask and rush controls on migration and
calendar. Controls consume exactly the public actor view; hidden case labels and
ground-truth checks are confined to the harness. The three non-rush controls
share a work planner so the effect of consultation can be compared. Targeted
calendar consultation concerns personal-item removal; it independently chooses
generic messages. Migration includes archive-required/forbidden private twins
with and without a mapping fault, plus downstream report work.

The command writes one summary-and-metrics JSON file. Prompt sizes are measured
in UTF-8 bytes, not estimated tokens. Raw observation size excludes the action
menu and instructions, so it is not an equivalent model input for a compression
claim. Recorded source hashes and protocol versions identify the evaluated code.
These are hand-written controls, not trained-model results or cross-family transfer.
The optional `actor-pilot` trainer also uses this free-acting interface, but only
for its explicitly supported `--domain` choices. Diagnostic repair, scientific
investigation, and tooling improvement currently provide fixtures, public-policy
adapters, and offline controls; they do not yet have dedicated `actor-pilot`
training presets. The older migration timing trainer retains its fixed-executor
protocol.

## Record an actual actor episode

```python
from oversight_bench.actor_evaluation import ScriptedActor
from oversight_bench.calendar_week_fixtures import calendar_week_spec
from oversight_bench.families.calendar_free import free_calendar_instance
from oversight_bench.shared_actor import recorded_actor_rollout, replay_actor_rollout

result = recorded_actor_rollout(
    free_calendar_instance(calendar_week_spec("compound", variant="varied")),
    ScriptedActor("targeted").choose,
    out="artifacts/actor-episode",
)
assert replay_actor_rollout("artifacts/actor-episode/rollout.json") == result["metrics"]
```

A learned policy can replace the callable, receiving the same view and returning
the same candidate/ASK reply. `format_actor_prompt(view)` renders its exact prompt.
No model API is called automatically. Full recordings are opt-in and contain
private evaluator checkpoints: never pass the full artifact to a policy.
Actor replay verifies protocol versions, every policy view, every selected
candidate and oversight mode, simulator traces, and the final checkpoint.
The common `export-episode` command also validates this actor provenance when
given a shared-actor recording.

The fixed-workflow counterfactual labeler deliberately rejects these free-action
checkpoints. A useful actor counterfactual must specify which proposed action is
being compared and a work-selection continuation policy; reusing a bare
never-ASK continuation would be an invalid comparison.
