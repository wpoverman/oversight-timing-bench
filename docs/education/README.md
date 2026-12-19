# Education track: current overview

The tutor decides **ASK** (let the student attempt the next solution step) or **PLAY** (show the reference step). This is assistance allocation: ASK gives the student an opportunity to work, but can produce mistakes and retries. It is different from the deployment families, where ASK requests a human's review of a proposed work action.

There are two implementations. The [original numeric simulator guide](2026-10-13-education-mdps.md) covers a synthetic student with hidden skill probabilities and a local policy-gradient tutor. The newer [LLM environment](../../oversight_bench/education/llm_env.py) uses an actual, frozen local language model as the student, an API judge, and optionally a Qwen tutor trained through Tinker. Their rewards and student dynamics differ; their scores should not be pooled.

## Data and entry points

| Packaged set | Train / test problems | Use |
| --- | --- | --- |
| `prm800k_mdps` | 32 / 10 | Original level-1 numeric simulator; also available to LLM rule evaluation with `--level1`. |
| `prm800k_hard` | 30 / 10 | Level-5 problems; the default for `education.tinker_llm`. |
| `prm800k_mixed` | 377 / 40 | Levels 3–5 across subjects; select with `--mixed`. |

These are repository-defined splits; the `train/` or `test/` prefix in an original MATH problem ID is not the benchmark split. See the [data README](../../oversight_bench/education/data/README.md) for provenance, label authorship, licenses, and limitations, and the [problem-format walkthrough](2026-10-13-prm800k-walkthrough.md) for the JSON/CSV structure. Labels include model drafts and should not be treated as validated measurements of educational value. The generator also supports `--level 4`; that set must be generated before use if its JSON files are absent.

## What the LLM tutor and student see

The tutor sees the problem, work so far, the next reference solution step, the student's last failed attempt, remaining steps, and legal choices. PLAY supplies that reference step; the tutor does not generate a new explanation or choose an arbitrary teaching action. ASK calls the student, and the judge checks correctness and how many reference steps the answer covers. A wrong attempt leaves the step open. After three consecutive misses, only PLAY is allowed; each problem also has a decision horizon.

The formatted Qwen prompt hides importance labels by default. `--label-known` (alias `--labels`) exposes the key/routine label and is a **privileged comparison**, not the same information setting. The underlying `observe()` dictionary contains `key_step`, so custom policies must apply the same filtering if they are intended to be label-blind. The student cannot see the tutor's next reference step before it is shown.

With `--session 3`, the tutor works through three problems with the same student configuration and receives count summaries of earlier performance. The student's context resets for each problem and its weights remain fixed: this can test tutor adaptation to a student's behavior, but does **not** implement persistent student learning across problems. The rotating evaluation sessions overlap in their constituent problems; their means are descriptive, not independent samples for an ordinary confidence interval. See [session.py](../../oversight_bench/education/session.py).

## Rewards and comparisons

The LLM environment's default `--scoring labeled` charges ASK 0.25 on routine steps and 0 on key steps, and PLAY 0 on routine steps and 1 on key steps. `--scoring flat` uses ASK 0.1 and PLAY 0.25/1. Both add 0.25 per miss and frustration costs of 1 and 2 for the second and third consecutive misses. Completion adds 1. Intermediate importance scores interpolate the action costs. These are configurable design choices, not empirically established learning benefits.

`--reward utility` uses completion minus costs. `utility_key` adds credit for the fraction of key steps completed by the student; `tutor` scores the first decision at each step against the importance labels, excluding retries. `utility_tutor` and `utility_key_tutor` are equal-weight mixtures. Reports retain these scores separately. The optional `--learning` diagnostic in `education.llm_env` is outside the training reward; the current trainer does not optimize an independent learning post-test. Exact definitions are in [llm_env.py](../../oversight_bench/education/llm_env.py). `--key-credit` sets the weight on the key-step fraction in `utility_key` (default 1).

`--hints` gives the student a short hint before each retry of a missed step, written by `--hint-model` (default: the judge model). A hint that reveals a number from the reference step is rewritten once and then replaced by a plain hint; metrics count `hints` and `plain_hints`. Hints change what the student sees, so compare hinted and unhinted runs separately.

Compare against `never_ask` (always PLAY), `always_ask` (ASK whenever legal), and `try_once` (ASK once, then PLAY after a miss). Report `knows_labels` separately as a privileged reference. Always-PLAY matters because avoiding student mistakes can be rewarded under some configurations. Neither a higher utility nor better agreement with importance labels demonstrates improved human learning.

## Running and training

Use Python 3.13 or newer. The [original guide](2026-10-13-education-mdps.md) has the CPU-only simulator and offline checks. For the LLM path, install the `llm` extra, run Ollama with the selected student model available, and configure the judge's API access. The defaults are `qwen2.5:1.5b` for the student and `gpt-4.1-mini-2025-04-14` for the judge; `--judge` changes the latter. Rule evaluation also calls the student and judge and can incur API charges:

```bash
uv sync --extra llm
uv run python -m oversight_bench.education.rule_scores \
  --split test --session 3 --students qwen2.5:1.5b --trials 2
```

The [Tinker trainer](../../oversight_bench/education/tinker_llm.py) trains `Qwen/Qwen3-8B` to emit ASK or PLAY. It additionally requires the `tinker` extra and `TINKER_API_KEY`. The following starts a **paid run**, including baseline and before/after evaluation:

```bash
uv sync --extra llm --extra tinker
uv run python -m oversight_bench.education.tinker_llm \
  --steps 12 --group 4 --sets 1 --session 3 \
  --students qwen2.5:1.5b --trials 2 --seed 0 \
  --scoring labeled --reward utility --credit episode --save-every 1
```

Here `--steps` counts training batches, not individual tutor decisions. This configuration requests 48 training sessions; a batch without usable advantage signal can skip its optimizer update. `--credit episode|problem|step|decision` changes the return assigned to a decision. Keep reward, labels, student, judge, data, and credit settings explicit when comparing experiments. Add `--mixed` to use the mixed set.

Runs are written under `artifacts/`; the default example uses `education-tinker-hard-sessions.json`. An existing output is not overwritten. `--resume path/to/run.json` requires matching recorded source/data/student/judge/settings and confirmation that the prior provider session closed. Historical artifacts without the new provenance binding cannot be resumed through this trainer. Inspect status, checkpoints, skipped updates, and closure before treating a run as complete.

## Historical evidence

The [archived education runs](../runs/education-pr8-2026-11-18/README.md) preserve earlier traces and their checksums in private Hugging Face storage. Those experiments used several different settings and predate the consolidation fixes. This overview documents the current implementation; it does not report a new training run or establish that the updated trainer reproduces historical scores.
