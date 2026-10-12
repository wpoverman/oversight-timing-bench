# How to run the education MDPs

The tutor chooses ASK (the student does the step) or PLAY (the tutor does it) on each step of 42 level-1 PRM800K problems. Each problem is its own MDP. The tutor trains on 32 problems and is scored on the other 10 (the test set). Everything runs locally on a CPU: no Tinker, no LLM.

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

Score per problem = +1 if solved + 20 × the gain in the student's chance of solving a similar problem alone − the costs. Higher is better.

To sweep a cost, edit its value, rerun with a different `--out` for each value, and compare the reports.

## Reading the report

- **Test MDPs** is the headline table: the 10 problems the tutor never trained on. **Train MDPs** is the same on the 32 training problems; close numbers mean no overfitting.
- Rows are policies: `trained` is the learned tutor; `never_ask`, `always_ask` and `ask_on_load_bearing` are fixed rules; `privileged_rule` sees the student's hidden type, so it is a reference, not a fair competitor.
- Columns are the three simulated students: `ready`, `missing_prereq` (lacks a prerequisite skill) and `mastered`. `mean` averages them.
- **Ask rates** show how often the trained tutor asks on load-bearing and routine steps for each student.
- **Learned weights** show what pushes the tutor toward ASK (positive) or PLAY (negative).

## Tests

```
uv run --extra test python -m pytest -q
```

## Files

- `oversight_bench/education/prm800k_mdps.py`: building, labeling, training and the report
- `oversight_bench/education/prm800k_chains.py`: turns PRM800K into one step chain per problem
- `oversight_bench/education/data/prm800k_mdps_{train,test}.json`: the 42 MDPs with labels applied
- `oversight_bench/education/data/prm800k_mdps_labels.csv`: the label sheet
- `docs/education-week-plan.md`: this week's plan and status
- `docs/archive/education-toy-environment.md`: background on the environment and the three student types
- `docs/prm800k-walkthrough.md`: how PRM800K itself is laid out
