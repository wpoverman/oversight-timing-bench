# How to run the education MDPs

This guide covers the original numeric student simulator and its text-policy experiments. For the current LLM-student environment, hard/mixed datasets, session training, and reward distinctions, start with the [education overview](README.md). Earlier run traces are preserved in the [historical evidence archive](../runs/education-pr8-2026-11-18/README.md).

The tutor chooses ASK (the student does the step) or PLAY (the tutor does it) on each step of 42 level-1 PRM800K problems. Each problem is its own MDP. The tutor trains on 32 problems and is scored on the other 10 (the test set). The default numeric-policy training runs locally on a CPU, without Tinker or an LLM; the optional language-policy pilot is described below.

## Setup

From the repo root, once:

```
uv sync --extra test
```

## Run the training

```
uv run python -m oversight_bench.education.prm800k_mdps run
```

This takes about 4 seconds. It trains for 9000 episodes with seed 0, prints the report and saves it to `artifacts/education-mdps-report.md`. Options: `--episodes N`, `--seed N`, `--out PATH`.

## Change the labels

The load-bearing labels live in `oversight_bench/education/data/prm800k_mdps_labels.csv` (one row per step, `load_bearing` is y or n). After editing it, load the labels into the MDP data, then rerun:

```
uv run python -m oversight_bench.education.prm800k_mdps apply oversight_bench/education/data/prm800k_mdps_labels.csv
uv run python -m oversight_bench.education.prm800k_mdps run
```

A step marked y is one the simulated student gets right about half the time; a step marked n is one they almost always get right.

Don't run the `select` command unless you want to rebuild the 42-problem set from scratch: it rewrites the MDP data and writes a blank label sheet.

## Change the costs (cost sweep)

The costs are `HAND_OVER_COSTS` in `oversight_bench/education/env.py`:

| | cost |
|---|---:|
| ASK | 0.1 |
| PLAY on a routine step | 0.25 |
| PLAY on a load-bearing step | 1.0 |
| each student miss | 0.25 |
| frustration | the 2nd miss in a row on one step costs 1, the 3rd costs 2, and so on |

Score per problem = +1 if solved + 20 × the gain in the simulator's probability of solving a similar problem alone − the costs. Higher is better. That probability is computed from hidden mastery updates; the student does not actually take a transfer exam, and this is not measured human learning.

Keep these costs fixed as a reference configuration. For sensitivity analysis, choose the alternative weights in advance and compare all policies under each setting; do not tune the reward just to make the learned policy beat the baselines.

## Reading the report

- **Test MDPs** is the headline table: the 10 problems the tutor never trained on. **Train MDPs** is the same on the 32 training problems. Both use the same two-skill student dynamics; similar scores alone do not establish absence of overfitting or mathematical generalization.
- Public rows are `never_ask`, `always_ask`, and `ask_once_then_play` (ask once on each step, then provide a worked step after a miss). The last is an adaptive baseline and a substantially stronger comparison than always asking.
- Gold-feature rows are `trained`, `ask_on_load_bearing`, and `gold_group_history`. The history rule permits two attempts after a prior success on the supplied skill, otherwise one. These use supplied skill or importance labels unavailable to a text-only tutor. They are useful same-information comparisons for the numeric controller, but extra-information references for a language policy. `privileged_rule` additionally uses private mastery and prerequisite state.
- Columns are the three simulated students: `ready`, `missing_prereq` (lacks a prerequisite skill) and `mastered`. `mean` averages them.
- **Ask rates** show how often the trained tutor asks on load-bearing and routine steps for each student.
- **Learned weights** show what pushes the tutor toward ASK (positive) or PLAY (negative).

## Experimental language-policy input

`TutorEnv.observe_text()` provides the mathematical problem, the current work, the
proposed worked step, and the observed student/tutor interactions. Student mistakes
include the actual sampled PRM800K answer when one is available. A missing recorded
answer is `null`; no answer is invented. Internal dataset/node IDs, gold importance
and skill labels, hidden mastery, private transfer state, costs and unobserved future
steps are excluded.

Preview a prompt locally (no model or API call):

```
uv run python -m oversight_bench.education.text_policy --actions PLAY PLAY ASK
```

`education.text_policy.policy(complete)` adapts a callback of the form
`complete(prompt_text, legal_actions) -> "ASK" | "PLAY"`. The callback receives the
text view, not the environment. This is also the interface used by the experimental
`education.tinker_pilot` runner; the numeric controller and existing training command remain
separate baselines. Invalid replies raise an error, rather than silently becoming a
valid action. A training runner still needs to handle invalid replies explicitly.

Use `--content redacted` to remove mathematical text while retaining observed
correct/incorrect outcomes, actor identities, progress and legal actions. Comparing
policies on the same fixed snapshots in both conditions tests reliance on math
content; full rollouts additionally measure the consequences of those choices.

This changes the policy's available information, not the student simulator. The 42
problems still use `key`/`routine` internally, and the reward still comes from
synthetic mastery updates. Giving an LLM text does not by itself demonstrate that it
uses mathematics. The next simulator change is concept-level annotation independent
of importance (for example, distributing multiplication versus solving a linear
equation), with separate student mastery and held-out concept combinations. That
requires new annotations and experiments rather than merely renaming the two skills.

## Opt-in mathematical error diagnostics

`education.skill_cases` adds a separate, deliberately small synthetic suite for
distribution, sign reversal, and fractions. It reuses the environment, costs,
ASK/PLAY actions, text adapter, and replay behavior. It leaves the 42 PRM800K
problems and their learner dynamics unchanged.

Each lesson has three exercises. A missing prerequisite causes both a low success
probability and an appropriate structural error: for example, expanding `2(x + 2)`
as `2x + 2`. An otherwise ready student can instead make a calculation slip such as
`2x + 5`. After one observed miss, the histories have identical failure counts and
progress, but their actual mathematical responses differ. The two observations are
identical when mathematical content is redacted. There is no public gold skill,
student type, importance label, error category, mastery, reward weight, or branch
result.

Run the offline diagnostics:

```
uv run python -m oversight_bench.education.skill_cases --out artifacts/education-skill-cases.json
```

The command reports repeated ASK/PLAY counterfactuals from each checkpoint with
the named `ask_once_then_play` continuation and uncertainty estimates. Preferences
are derived from executed rewards, and depend on the stated costs and simulator;
they are not permanent labels. It also evaluates full episodes against always ask,
never ask, ask once, and a transparent rule that reads the mathematical error, plus
that rule with mathematics hidden. The rule is a hand-written, suite-specific
baseline, not evidence of a trained model understanding mathematics.

All student variants and rollout seeds for one coefficient group stay in the same
split. There are six training groups and six test groups, two of each skill per
split. Test coefficients differ; the three mathematical error mechanisms are shared.
This tests whether the observation contains useful content, not generalization to
new domains. `Case.reset()` returns the ordinary `TutorEnv`, so the existing
`text_policy.policy(complete)` callback can run these episodes. The existing Tinker
runner also selects the suite explicitly. Preview its complete manifest, public
baselines, probes, and source snapshot without making any API calls:

```python
from oversight_bench.education.tinker_pilot import run

run(
    "artifacts/education-skill-pilot-dry",
    dataset="skill_cases",
    train_episodes=12,
    balanced=True,
    dry_run=True,
)
```

For an authorized paid pilot, use a fresh output directory with `dry_run=False`
and a Tinker credential in the environment. The existing spend guard, token masks,
invalid-reply handling, checkpointing, frozen evaluation, redacted probes, and replay
records apply unchanged. Twelve training episodes cover all six training groups
crossed with both student profiles once; all twelve held-out profile/group pairs
are evaluated. The default `dataset="prm800k"` preserves the original 20- and
96-episode case manifests exactly. New synthetic runs record `dataset` in settings
and group IDs in the private manifest; those fields never enter policy input.

The error channels are intentionally clean: structural mistakes imply a missing
prerequisite in this simulator. Real students also make overlapping and ambiguous
errors. Future versions should add that uncertainty and validate learning dynamics
against student data. Current rewards remain synthetic mastery gains, and no new
language-model learning result is established by this offline diagnostic.

## Tests

```
uv run --extra test python -m pytest -q
```

## Files

- `oversight_bench/education/prm800k_mdps.py`: building, labeling, training and the report
- `oversight_bench/education/prm800k_chains.py`: turns PRM800K into one step chain per problem
- `oversight_bench/education/data/prm800k_mdps_{train,test}.json`: the 42 MDPs with labels applied
- `oversight_bench/education/data/prm800k_mdps_labels.csv`: the label sheet
- `docs/education/2026-10-13-prm800k-walkthrough.md`: how PRM800K itself is laid out
