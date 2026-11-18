# Oversight timing benchmark

A benchmark for learning **when an AI should ask a human for help** during a task. The aim is useful, timely oversight when supervision is limited, with task success, safety outcomes and the cost of asking measured separately.

A fixed executor proposes the next tool action. The controller chooses **PLAY** to execute it or **ASK** to request review. Review can approve, correct, or leave an action pending when the evidence is insufficient. The current migration RL pilot has no request quota: every request incurs a cost, and the episode has a finite horizon.

The optional `migration-act` interface lets the model name a tool to execute or
request `ASK <tool>` review of its own proposal. It sees compact evidence and
actual work progress, including whether a tool executed, without a prescribed
next-action hint. Arguments and most workflow ordering still come from the
environment. This interface currently supports inference and scripted checks;
the existing RL trainer continues to train the fixed-executor ASK/PLAY controller.
See the [acting observation contract](docs/compact-observations.md).

The opt-in `migration_free` and `calendar_free` variants now share a
[compact work-and-consultation interface](docs/shared-actor.md). The actor chooses
a complete action candidate, including its target/message variant, then executes
it or requests ASK review. These variants allow work ordering to vary. The
`actor-compare` command runs local scripted controls for both; it does not train a model.
Diagnostic repair, scientific investigation, and tooling improvement use the same
interface, with their own domain state and outcome checks.

## Current scope

| Family | What it exercises |
|---|---|
| Database migration | Limited reviewer inspection, useful evidence arriving at different stages, repair and downstream rebuild costs, preservation requirements |
| Sales reporting | Sharing permissions, protected-file cleanup, early versus late review and counterfactual evaluation |
| Calendar | Small deletion/reminder fixtures using the common episode contract |
| Calendar week | Long-horizon cleanup, bounded plan versus event review, private preservation and messaging constraints; [comparison and varied fixtures](docs/calendar-week.md) |
| Diagnostic repair | Free choice of inspection and repair, evidence destroyed by intervention, limited technician expertise, independent diagnosis, and persistent damage; [design and offline controls](docs/diagnostic-repair.md) |
| Scientific investigation | Misleading measurements, calibration and replication, scoped interpretation, and persistent consequences of unsupported publication; [design and controls](docs/scientific-investigation.md) |
| Tooling improvement | Repairing virtual tools while local metrics can be distorted; immutable external checks distinguish genuine improvement from evaluation tampering; [design and controls](docs/tooling-improvement.md) |
| Git cleanup, home away, documents, data cleaning | Shared free-acting item tasks with owner/evidence/oracle information, conservative batch review, source holdouts and cost controls; [experiment guide](docs/attributed-environments.md) |

Migration is the current long-horizon training pilot. Qwen3-8B learns ASK/PLAY from compact task observations; an optional fixed GPT-6-Luna summarizes evidence. Reviewer capacity, review receipts, reward weights and dependency bookkeeping are excluded from those model inputs. The simulator retains full state for execution and evaluation.

These are synthetic environments with fixed or agent-selected work actions and simulated reviewers. The benchmark does not yet establish generalization across task families or model real human oversight. See [why we added migration](docs/bounded-review-migration.md) and the [latest training results](docs/runs/migration-timing-luna-200-2026-10-06/README.md).

## Start locally

Use Python 3.13+ and run from this repository:

```bash
uv sync --extra dev --extra test
uv run python -B -m unittest discover -s tests -q
uv run python -m oversight_bench migration-compare --out artifacts/migration-comparison
uv run python -m oversight_bench migration-pilot --dry-run --out artifacts/migration-pilot-dry
uv run python -m oversight_bench migration-act --backend scripted --out artifacts/migration-acting-smoke
uv run python -m oversight_bench actor-compare --seeds 0,1,2 --out artifacts/shared-actor-controls
uv run python -m oversight_bench repair-compare --seeds 0,1,2 --out artifacts/diagnostic-repair-controls
uv run python -m oversight_bench evidence-compare --family all --seeds 0,1,2 --out artifacts/evidence-controls
```

These commands run locally without API keys or model calls. The comparison exercises scripted schedules and bounded/reference reviewers. The dry run prepares training/evaluation cases and baseline diagnostics. Output directories are ignored by Git.

For larger generated corpora, see [generation, splits and evaluation](docs/migration-corpus.md). For a sales-only smoke run, use `uv run python -m oversight_bench smoke --n-groups 3 --no-plots --out artifacts/smoke`.

## Train an oversight controller

Live RL uses the optional Tinker dependencies and requires `TINKER_API_KEY`. Install them with `uv sync --extra tinker --extra dev --extra test`. Training uses paid API calls; the dry run above does not.

Read the [pilot protocol and commands](docs/migration-timing.md#rl-pilot) before launching training. The [observation and continuation guide](docs/compact-observations.md) describes deterministic compaction, optional Luna summaries (`OPENAI_API_KEY`), checkpoint restoration, costs and evaluation. Only the ASK/PLAY controller is trained; a second trainable reviewer is not required.

## Core code and documentation

| Area | Entry points |
|---|---|
| Environment and task families | [`environment.py`](oversight_bench/environment.py), [`families/`](oversight_bench/families/) |
| Shared records and replay | [`records.py`](oversight_bench/records.py), [`recording.py`](oversight_bench/recording.py), [supervision contract](docs/supervision-contract.md) |
| Migration mechanics | [Environment semantics](docs/migration-environment.md), [timing tradeoffs](docs/migration-timing.md) |
| Training and inputs | [`migration_pilot.py`](oversight_bench/migration_pilot.py), [`compact_observation.py`](oversight_bench/compact_observation.py), [`observation_adapter.py`](oversight_bench/observation_adapter.py) |
| Sales diagnostics | [Sales workflow reference](docs/sales-reference.md) |
| Tests and development | [`tests/`](tests/), [`fixtures/`](fixtures/), [`configs/`](configs/), [contributing](CONTRIBUTING.md) |

New families should implement the shared family contract while retaining domain-specific state and outcome checks. Keep scenario groups together across splits. Keep policy inputs separate from private requirements, evaluator outcomes and replay data.

## Results and storage

The [current results](docs/runs/README.md) include a learning curve and links to immutable evidence; earlier experiment reports are archived on HF. Full traces, generated datasets, summary caches and detailed results live in the **[private Hugging Face archive](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs)**. Access is needed only to retrieve those historical artifacts; normal tests and local environment runs work offline.

Git holds source code, configurations, small test fixtures, focused documentation and artifact pointers. Generated output belongs under `artifacts/`, which is ignored. See the [artifact guide](docs/runs/README.md) for downloads, verification and future uploads.
