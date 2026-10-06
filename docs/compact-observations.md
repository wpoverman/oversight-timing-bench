# Task-facing observations and a fixed summarizer

The [unchanged continuation to 200 episodes](runs/migration-timing-luna-200-2026-10-06/README.md)
retained 6/8 safe completions but brought no further evaluation improvement:
mean utility was 1.975 at 120, 1.94375 at 160, and 1.9125 at 200. The final policy
added two unnecessary requests and still missed early mapping review. This extension
cost about $0.52 in estimated tokens; no exploration intervention was added.

The [fivefold continuation](runs/migration-timing-luna-5x-2026-10-06/README.md) reached
120 training episodes and 30 retained updates. Final safe completion recovered
from 4/8 to 6/8 and mean utility rose from −2.594 to 1.975, for about $0.67 in
additional estimated token costs including recovery. The useful review returned
at cutover; the controller still did not learn the earlier, cheaper intervention.

The [completed Luna pilot](runs/migration-timing-luna-2026-10-06/README.md)
reduced Qwen prompt tokens by 86.7% against the old rendering and 48.3% against
deterministic compaction on the same states. Combined estimated token cost was
$0.180. Held-out safe completion fell from 6/8 to 4/8 after six RL updates, so
the result demonstrates cheaper inputs, not successful learning of oversight timing.

The controller should learn when human involvement helps from the task it is
doing, not from simulator bookkeeping or an explicit description of the scoring
function. The migration pilot now shows a task, a naturally described proposed
action, ordinary progress, and evidence produced by task tools. It does not show
review receipts, reviewer capacity, inspection scope, request counts, reward
coefficients, dependency manifests, export queues, or rebuild counters. The
environment still uses its full state to execute actions and calculate rewards.
Removing information from the observation does not remove its physical consequences.

The deterministic `compact` mode is the default. An allowlist constructs the
task view from the public observation; it never receives private requirements or
evaluator outcomes. Repeated evidence is represented once using compact tables.
Observed mapping corrections replace old proposal values, and an actual database
comparison supersedes the earlier plan. Historical count checks and cleanup inspections remain explicitly
historical, even after later actions change the database or create an archive. This is a partially observed interface, not a claim that each prompt
contains a complete Markov state.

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

To extend a completed run to five times its original 24 training episodes:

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
validated Luna cache without charging its earlier API usage to the new run. The
96 fresh episodes retain the original task-profile proportions, with disjoint
group IDs and seeds. The eight evaluation cases remain fixed. Evaluations at
48, 72, 96, and 120 cumulative training episodes describe the learning curve;
they do not change training or select which checkpoint is reported. Each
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
