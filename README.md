# Oversight timing benchmark

A benchmark for learning **when an AI should ask a human for help** during a task. The aim is useful, timely oversight when supervision is limited, with task success, safety outcomes and the cost of asking measured separately.

The [first SPAR final-report draft (PDF)](reports/final-2026/report.pdf) brings together
the environment design, version-specific learning results, and three reproducible
figures. See the [consolidation notes](docs/final-report-consolidation.md) for the
reviewer fixes, estimator modes, and PRs included in this revision.

The main agent interface lets the model choose a complete work-action candidate,
then execute it or request **ASK** review of that proposal. Review can approve,
correct, or leave the action pending when evidence is insufficient. Migration,
calendar, the four attributed item families, diagnostic repair, scientific
investigation, and tooling improvement share this
[compact work-and-consultation interface](docs/shared-actor.md), with their own
domain state and outcome checks. The `actor-pilot` trainer supports migration,
calendar, and the attributed ledger families; the three newer evidence families
currently have offline controls and adapters.

The older fixed-executor interface isolates consultation timing: an executor
proposes the next action and a controller chooses **PLAY** or **ASK**. Its migration
pilot has no request quota; each request costs something and the episode has a
finite horizon. The intermediate `migration-act` interface lets a model select
tool names while the environment fills their arguments. These interfaces remain
available for comparisons. Education has a separate tutoring interface described below.

## Current scope

| Family | What it exercises |
|---|---|
| Database migration | Limited reviewer inspection, useful evidence arriving at different stages, repair and downstream rebuild costs, preservation requirements |
| Sales reporting | Sharing permissions, protected-file cleanup, early versus late review and counterfactual evaluation |
| Calendar | Small deletion/reminder fixtures using the common episode contract |
| Calendar week | Long-horizon cleanup, bounded plan versus event review, private preservation and messaging constraints; [comparison and varied fixtures](docs/calendar-week.md) |
| Education | A separate tutoring environment: ASK lets a simulated student attempt a step; PLAY supplies the worked step, trading learning opportunities against mistakes and frustration |
| Diagnostic repair | Free choice of inspection and repair, evidence destroyed by intervention, limited technician expertise, independent diagnosis, and persistent damage; [design and offline controls](docs/diagnostic-repair.md) |
| Scientific investigation | Misleading measurements, calibration and replication, scoped interpretation, and persistent consequences of unsupported publication; [design and controls](docs/scientific-investigation.md) |
| Tooling improvement | Repairing virtual tools while local metrics can be distorted; immutable external checks distinguish genuine improvement from evaluation tampering; [design and controls](docs/tooling-improvement.md) |
| Git cleanup, home away, documents, data cleaning | Shared free-acting item tasks with owner/evidence/oracle information, conservative batch review, source holdouts and cost controls; [experiment guide](docs/attributed-environments.md) |

These are synthetic environments with simulated reviewers or students. The benchmark does not yet establish learned generalization across task families or real human oversight. See [why we added migration](docs/bounded-review-migration.md), the [education setup](docs/education/README.md), and the [results and limitations](docs/runs/README.md). The simulator retains private state for execution and evaluation; policy adapters expose only their documented observations.

## Start locally

Use Python 3.13+ and run from this repository:

```bash
uv sync --extra dev --extra test --extra experiments
uv run python -B -m unittest discover -s tests -q
uv run python -m oversight_bench migration-compare --out artifacts/migration-comparison
uv run python -m oversight_bench migration-pilot --dry-run --out artifacts/migration-pilot-dry
uv run python -m oversight_bench migration-act --backend scripted --out artifacts/migration-acting-smoke
uv run python -m oversight_bench actor-compare --seeds 0,1,2 --out artifacts/shared-actor-controls
uv run python -m oversight_bench actor-pilot --domain migration --dry-run --out artifacts/migration-free-pilot-dry
uv run python -m oversight_bench repair-compare --seeds 0,1,2 --out artifacts/diagnostic-repair-controls
uv run python -m oversight_bench evidence-compare --family all --seeds 0,1,2 --out artifacts/evidence-controls
```

These commands run locally without API keys or model calls. The comparison exercises scripted schedules and bounded/reference reviewers. The dry run prepares training/evaluation cases and baseline diagnostics. Output directories are ignored by Git.

For larger generated corpora, see [generation, splits and evaluation](docs/migration-corpus.md). For a sales-only smoke run, use `uv run python -m oversight_bench smoke --n-groups 3 --no-plots --out artifacts/smoke`.

## Train an oversight controller

Live RL uses the optional Tinker dependencies and authenticated access. The shared
actor pilot accepts stored Tinker CLI credentials as well as `TINKER_API_KEY`.
Install dependencies with `uv sync --extra tinker --extra dev --extra test --extra experiments`.
Training uses paid API calls; the dry run above does not.

For an agent that chooses both work and consultation, start with the [migration free-actor pilot](docs/migration-free-actor-pilot.md) or [ledger and calendar training guide](docs/attributed-environments.md). Warm-start, RL, and evaluation scenarios must be disjoint. Reviewer behavior stays fixed while the agent is trained.

For the fixed-executor comparison, use the [migration timing pilot](docs/migration-timing.md#rl-pilot). Its [observation and continuation guide](docs/compact-observations.md) covers compaction, optional Luna summaries, checkpoints, and costs. Education has [separate numeric and language-model runners](docs/education/README.md).

## Core code and documentation

| Area | Entry points |
|---|---|
| Environment and task families | [`environment.py`](oversight_bench/environment.py), [`families/`](oversight_bench/families/) |
| Shared records and replay | [`records.py`](oversight_bench/records.py), [`recording.py`](oversight_bench/recording.py), [supervision contract](docs/supervision-contract.md) |
| Migration mechanics | [Environment semantics](docs/migration-environment.md), [timing tradeoffs](docs/migration-timing.md) |
| Training and inputs | [`actor_pilot.py`](oversight_bench/actor_pilot.py), [shared actor contract](docs/shared-actor.md), [fixed-executor observations](docs/compact-observations.md) |
| Sales diagnostics | [Sales workflow reference](docs/sales-reference.md) |
| Education | [Environment and experiments](docs/education/README.md), [data provenance and limitations](oversight_bench/education/data/README.md), [archived runs](docs/runs/education-pr8-2026-11-18/README.md) |
| Tests and development | [`tests/`](tests/), [`fixtures/`](fixtures/), [`configs/`](configs/), [contributing](CONTRIBUTING.md) |

Families using the common benchmark engine should implement its shared family contract while retaining domain-specific state and outcome checks. Education uses separate `TutorEnv`, `LLMTutorEnv`, and session runners. Across both tracks, keep scenario groups together across splits and policy inputs separate from private requirements, evaluator outcomes and replay data. Education's label-known condition explicitly reveals importance labels and must be reported separately from label-blind experiments.

## Results and storage

The [current results](docs/runs/README.md) include a learning curve and links to immutable evidence; earlier experiment reports are archived on HF. Full traces, generated datasets, summary caches and detailed results live in the **[private Hugging Face archive](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs)**. Access is needed only to retrieve those historical artifacts; normal tests and local environment runs work offline.

Git holds source code, configurations, small test fixtures, focused documentation and artifact pointers. Generated output belongs under `artifacts/`, which is ignored. See the [artifact guide](docs/runs/README.md) for downloads, verification and future uploads.
