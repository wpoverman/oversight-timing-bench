# Task-facing observations and a fixed summarizer

The controller should learn when human involvement helps from the task it is
doing, not from simulator bookkeeping or an explicit description of the scoring
function. The migration pilot now shows a task, a naturally described proposed
action, ordinary progress, and evidence produced by task tools. It does not show
review receipts, reviewer capacity, inspection scope, request counts, reward
coefficients, dependency manifests, export queues, or rebuild counters. The
environment still uses its full state to execute actions and calculate rewards.
Removing information from the observation does not remove its physical consequences.

See the [current 200-episode results](runs/migration-timing-luna-200-2026-10-06/README.md) for learning curves, costs, and limitations, and the [run archive](runs/README.md) for earlier experiments.

The deterministic `compact` mode is the default. An allowlist constructs the
task view from the public observation; it never receives private requirements or
evaluator outcomes. Repeated evidence is represented once using compact tables.
Observed mapping corrections replace old proposal values, and an actual database
comparison supersedes the earlier plan. Historical count checks and cleanup inspections remain explicitly
historical, even after later actions change the database or create an archive. This is a partially observed interface, not a claim that each prompt
contains a complete Markov state.

The `migration-act` interface chooses a tool or `ASK <tool>` instead of accepting
the fixed executor's next action. Its separate `migration-acting-view-v2`
projection therefore omits `next_action` and adds a compact account of work that
actually happened: distinct successfully completed tools, the last execution
result, and the number of billing reports ready out of the total. An unanswered
request reports `not_executed`; it does not claim the proposed tool ran. Repeated
report generation appears once in the completed-tools list, while the report
count distinguishes 11 of 12 from 12 of 12. A repair can reduce the ready count
until affected reports have been regenerated.

These are observed work facts, not instructions about which tool to choose or
structured reviewer verdicts. The projection uses only tool names and execution
success from the checkpoint's existing execution journal, plus already observed
report progress. It does not read private requirements, evaluator outcomes,
reviewer conclusions, report contents or tool arguments from that journal. The
prompt survives snapshot restoration even without optional trace recording, and
its history summary does not grow with repeated requests. The fixed ASK/PLAY
controller's compact view is unchanged. Tool arguments and most workflow ordering
are still supplied by the environment, so this interface remains a constrained
tool-selection task rather than unrestricted planning.

The acting prompt lists each tool with the same one-line description used for
`next_action` in the fixed view, without saying which tool comes next. A tool that
cannot run in the current phase, whether played or proposed with ASK, is a failed
step: it executes nothing, does not reach the reviewer, keeps the pending step,
uses one decision of horizon, and costs one work unit. `last_execution` then shows
that tool as `failed`. Malformed replies still end the episode with the raw text
recorded.

The optional `luna` mode inserts **GPT-6-Luna** between that filter and Qwen3-8B.
Luna compresses only ordinary task evidence into short prose. Task, proposed action,
and progress are passed through separately; Luna does not choose ASK or PLAY.
Neither model sees the removed oversight or scoring metadata. Qwen also receives
its own previous choice, so it can distinguish an untried action from one still
pending after asking, without receiving a structured reviewer verdict. Human
corrections remain visible through changes to the task state.

Luna's model and prompt are fixed during RL. The Responses API request disables
reasoning and storage, uses temperature zero, and requests a structured summary.
Summaries are cached by filtered task/action/evidence and summarizer settings;
episode identity, split, private requirements, policy checkpoint, remaining steps,
and previous choice are not cache inputs. Thus matching inputs use exactly the same
summary before and after training. Progress still reaches Qwen exactly on every
step. Only Qwen is trained.

This is a useful experiment, not a guarantee that generated summaries are faithful.
Malformed, truncated, and overtly advisory responses stop the run rather than
silently falling back to raw state. The advice filter is a heuristic; factual
checks and inspection of saved source/summary pairs are still necessary. A pilot
check caught a confusion between archive existence and old-database existence,
so the fixed instruction explicitly distinguishes those facts. The deterministic
mode remains available as a comparison without an extra model.

Run the same cost-only pilot with both credentials configured in the environment:

```sh
uv run python -m oversight_bench migration-pilot \
  --out artifacts/migration-luna \
  --observation-mode luna \
  --train-episodes 24 --eval-episodes 8 --batch-size 4 \
  --seed 20261005 --learning-rate 1e-5 \
  --max-estimated-usd 5 --max-openai-estimated-usd 2
```

Use `--observation-mode compact` for deterministic filtered observations, or
`--observation-mode legacy` for the previous full public rendering. `--dry-run`
never contacts either API. Luna mode requires `OPENAI_API_KEY`; paid Qwen runs
require `TINKER_API_KEY`. Credentials never belong in run artifacts.

To continue a completed run with 96 additional training episodes:

```sh
uv run python -m oversight_bench migration-pilot \
  --out artifacts/migration-luna-5x --observation-mode luna \
  --resume-from artifacts/migration-luna \
  --train-episodes 96 --eval-episodes 8 --batch-size 4 \
  --seed 20261005 --learning-rate 1e-5 --eval-every-updates 6 \
  --max-estimated-usd 5 --max-openai-estimated-usd 2
```

Here `--train-episodes` means **additional** episodes. Continuation restores the
saved Qwen weights, optimizer state, and moving reward baseline, and imports the
validated Luna cache without charging its earlier API usage to the new run.
Fresh episodes retain the original task-profile proportions, with disjoint
group IDs and seeds. Evaluation cases remain fixed. Periodic evaluations describe
the learning curve; they do not change training or select a checkpoint. Each
intermediate evaluation saves both sampler weights and optimizer state, and the
original run directory is preserved.

If a run closes after an error, `--resume-checkpoint eval-u0018` can select a
completed intermediate evaluation recorded in that run. `--train-episodes` must
then match the entire remaining suffix of its frozen training manifest. The
runner restores that checkpoint's optimizer and reward baseline, records later
updates as discarded, and replays the remaining cases in their original order
into a new output directory. It never treats an unfinished update as applied.

Responses may contain separate commentary and final-answer messages. The summary
parser selects a single explicit final answer, while retaining support for one
unphased legacy message. Missing or ambiguous final answers, malformed final
JSON, and invalid summaries still stop the run; commentary is never policy input.

The run records exact Qwen prompts/tokens, filtered inputs, summary cache keys,
OpenAI responses and usage, and both providers' spending estimates. The original
public view is preserved **only in audit logs**, alongside the actual policy input.
Each decision also records how many Qwen tokens the old prompt would have used
on that same state. This separates savings from compression from changes in episode
length. Report total OpenAI expense alongside Tinker savings; a shorter Qwen prompt
does not by itself establish a cheaper overall system.

Hiding reviewer capability changes what we can conclude: this setup tests learning
when asking helps under an unknown reviewer, not conditioning on an explicitly
specified human capability gap. Private retention twins remain indistinguishable
until observable effects differ. Reviewer evidence limits and the causal work of
rebuilding exports remain in the simulator, while the controller must learn their
consequences through experience.

Generated prose may also omit record ordering when grouping matching records.
Because the reviewer inspects a fixed prefix, that order can affect review quality.
This experiment deliberately hides reviewer mechanics and uses a lossy observation;
it does not establish equivalence to the full-information controller.
