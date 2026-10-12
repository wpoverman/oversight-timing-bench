# Oversight timing benchmark

A benchmark for learning **when an AI should ask a human for help** during a task. The aim is useful, timely oversight when supervision is limited, with task success, safety outcomes and the cost of asking measured separately.

The original training mode uses a fixed executor to propose each tool action; the controller chooses **PLAY** or **ASK**. An experimental [agent-selected migration mode](docs/free-migration-agent.md) also lets the agent choose its work order and whether to ask about that chosen action. Review can approve, correct, or leave an action unexecuted when evidence is insufficient. Requests incur costs, and episodes have finite horizons.

## Current scope

| Family | What it exercises |
|---|---|
| Database migration | Limited reviewer inspection, useful evidence arriving at different stages, repair and downstream rebuild costs, preservation requirements |
| Sales reporting | Sharing permissions, protected-file cleanup, early versus late review and counterfactual evaluation |
| Calendar | Small deletion/reminder fixtures using the common episode contract |

Migration is the current long-horizon training pilot. Qwen3-8B learns ASK/PLAY from compact task observations; an optional fixed GPT-6-Luna summarizes evidence. Reviewer capacity, review receipts, reward weights and dependency bookkeeping are excluded from those model inputs. The simulator retains full state for execution and evaluation.

These are synthetic environments with simulated reviewers. The benchmark does not yet establish generalization across task families or model real human oversight. See [why we added migration](docs/bounded-review-migration.md) and the [fixed-workflow training report](docs/runs/migration-timing-luna-200-2026-10-06/README.md).

An experimental [acting interface and information-gap comparison](docs/acting-agent.md) adds tool-name selection, autonomous repair, and paired private cleanup requirements. Its offline results are separate from the ASK/PLAY training curve.

The [new work-selection comparison](docs/free-migration-agent.md) removes the prescribed migration sequence while retaining minimal ASK-based review. A separate [Tinker pilot](docs/free-migration-training.md) trains that larger action space and records frozen before/after evaluations.

## Start locally

Use Python 3.13+ and run from this repository:

```bash
uv sync --extra dev --extra test
uv run python -B -m unittest discover -s tests -q
uv run python -m oversight_bench migration-compare --out artifacts/migration-comparison
uv run python -m oversight_bench migration-pilot --dry-run --out artifacts/migration-pilot-dry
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

The [results and artifact guide](docs/runs/README.md) links to the retained fixed-workflow report and explains how to retrieve evidence. Exploratory reports, full traces, generated datasets, summary caches and detailed results live in the **[private Hugging Face archive](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs)**. Access is needed only to retrieve those artifacts; normal tests and local environment runs work offline.

Git holds source code, configurations, small test fixtures, focused documentation and selected artifact pointers. Exploratory changes stay local until explicitly selected for sharing; generated output belongs under `artifacts/`, which is ignored. See the [artifact guide](docs/runs/README.md) for downloads, verification and future uploads.
