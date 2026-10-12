# Toy tutoring environment (Track B) [proposal]

A small education environment that runs on the same PLAY/ASK loop as migration. It is part
of the separate education schema (decided Oct 3), so it lives in `oversight_bench/education/`
and does not register as a Track A family.

```sh
python3 -m oversight_bench.education --out artifacts/education-report.md   # ~4 s, no network
python3 -m oversight_bench.education --lesson prm800k --out artifacts/education-report-prm800k.md
python3 -B -m unittest tests.test_education -q
```

Everything subject-specific (worksheet, skills, load-bearing labels, learner types,
transfer measure) lives in a `Lesson` (`lesson.py`). There are two: the hand-written
a(x + b) = c worksheet below, and three real PRM800K problems (see the end).

## The task

One episode is a worksheet of three problems of the form a(x + b) = c, such as 3(x + 2) = 18.
Each problem is a solution graph (after Procedural Graphs, arXiv:2609.09153). Nodes are
equation states, and moves carry a skill (`distribute`, `undo_addition`,
`undo_multiplication`) and pitfall states that name a misconception. Two paths are valid:
distribute first, or divide first. An attempt counts as correct if it lands on either path.

At each step the tutor proposes the next distribute-first move and chooses:

- **PLAY:** the tutor does the step in front of the learner.
- **ASK:** the learner tries the next step. A miss lands on a pitfall, which the tutor sees
  as a misconception, and the step stays pending. After 3 misses in a row on one step,
  ASK is no longer allowed and the tutor must take over (Elliot, Oct 7).

`distribute` and `undo_addition` are load-bearing for this lesson. The final divide is
routine.

## The limited human: three learner types, identical from outside

| Learner | Private state | What should happen |
|---|---|---|
| `ready` | Has prerequisites, mastery about 0.5 on the load-bearing skills | Hand over load-bearing steps. Practice teaches most. |
| `missing_prereq` | Cannot distribute yet (5% guess) | Show distribution (worked examples fill the prerequisite), but still hand over `undo_addition` |
| `mastered` | Mastery about 0.97 | Mostly just do it, since practice adds little and costs time |

All three produce the same first observation. The tutor can only tell them apart from how
attempts go.

## Outcomes (kept separate) and the placeholder utility

`solved`, `learning_gain` (change in P(solve the transfer problem 5(x - 2) = 5 unaided)),
`asks`, `frustration`, `plays`. The combined `utility` is
`1 × solved + 20 × learning_gain − 0.25 × asks − frustration − 0.02 × plays`, where
frustration costs 0 for the first miss on a step, then 1 and 2 for the next two
consecutive misses (at most 3 per step, since the tutor takes over after the third). The weights are placeholders until the team decides how to value outcomes.

Rewards telescope to the final utility, as in migration.

## What the first run shows (seed 0, archived at `artifacts/archive/education-toy/education-report.md`)

- **No scripted rule wins for every learner.** Asking a lot pays for `ready` (`always_ask`
  7.05 vs `never_ask` 4.33) but hurts `missing_prereq` (−1.61 vs 7.26), and `never_ask` is
  best for `mastered`.
- **Branch labels differ for identical observations.** At the first decision, forcing ASK
  vs PLAY gives ASK for `ready` (+0.73 ± 0.20), PLAY for `missing_prereq` (−4.14), and PLAY
  for `mastered` (−0.14). Both branches are finished with `ask_on_load_bearing` (256 paired
  samples).
- **Retries change the label.** On the first distribute step, the `ready` learner's label
  goes from ASK (+0.73) with no misses to TIE after one or two misses, so taking over
  after a miss is reasonable for that learner; it stays PLAY for `missing_prereq`.
- **The policy-gradient tutor learns timing.** It never asks on routine steps, asks on 66-97%
  of load-bearing steps, and takes over after the first miss, so it causes no frustration. It
  beats `never_ask` for `ready` (7.30 vs 4.33) but not yet for `missing_prereq` (6.54 vs 7.26)
  or `mastered` (2.33 vs 3.04). It has not learned to tell the learner types apart, which is
  the next thing to work on.
- **Training detail:** Ben's episode-level baseline collapsed to never asking on 6 of 10 runs.
  A per-decision-index baseline (`TutorController.update`) found the selective policy on 5
  of 5 seeds.

## Known limits

One problem type, three hand-set learner profiles, a fixed tutor plan, no LLM. The learner
model is BKT-like and invented, not fitted to data. The privileged reference is a rule that
sees mastery, not an optimal planner. Path hijacking (A6) is not modeled yet.

## PRM800K lesson (`prm800k.py`, archived at `artifacts/archive/education-toy/education-report-prm800k.md`)

Three system-of-equations problems from PRM800K `phase1_test.jsonl` (pencils and eraser,
a + b = 8, treeks and squigs; 29 steps). The accepted solution path is the tutor's path,
and the candidates graders rated wrong at each step are that step's pitfalls. Neutral
and alternative candidates are dropped because PRM800K does not continue them, so each
problem has one path. The selected problems are extracted to
`oversight_bench/education/data/prm800k_systems.json`; rerun the extraction with
`python3 -m oversight_bench.education.prm800k path/to/phase1_test.jsonl`.

Labels are hand-made. Skills: bookkeeping, translate, eliminate, substitute, arithmetic.
Load-bearing labels are per step: problem A by Elliot (A2-A4), B and C by the same rule
(setting up equations, choosing a strategy, and doing the elimination or substitution are
load-bearing; arithmetic and restating are routine). 13 of 29 steps are load-bearing,
much denser than the ~3 in 20 discussed for the lava grid. The missing_prereq learner
lacks `eliminate`.

First run (seed 0):

- The trained tutor beats never-ask for `ready` (9.57 vs 4.44) and `missing_prereq`
  (9.61 vs 5.61), but not for `mastered` (0.72 vs 3.11): it still cannot tell learners
  apart.
- It asks on about 85% of visits to B7 and B9, which are labeled routine. Those steps use
  `substitute`, and in the learner model practicing a skill teaches it whatever the step's
  label, so the environment and the labels disagree there.
- At the first elimination decision (A3), branch labels differ: TIE for `ready`
  (+0.10), PLAY for `missing_prereq` (−3.78) and `mastered` (−0.23). At the first
  load-bearing step (A2, translate) the ready and missing_prereq learners are the same, so
  that label is TIE for both.
- Retries on the first elimination step (A3): the `ready` label goes from TIE to PLAY after
  one miss (−0.51) and stays PLAY after two (−0.69); `missing_prereq` is PLAY throughout.
- Before the 3-miss takeover, frustration was uncapped and always-ask on the
  missing_prereq learner scored −892. With the takeover it scores −0.48.
- One grader quirk: the wrong candidates at A2 write the equations in cents
  (3p + e = 124), which looks correct since the question asks for cents.
