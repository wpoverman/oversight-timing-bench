# Scaling the tutor to PRM800K: plan and decisions

Written Oct 8, 2026. It records what Elliot decided on Oct 7 to 8, explains how the toy setup works as an MDP, and explains what changes when it covers hundreds of problems. For how PRM800K itself is laid out, see `docs/prm800k-walkthrough.md`.

## Decisions

| # | Decision | Why |
|---|---|---|
| 1 | **One correct path per problem.** If several solutions reach the right answer, use one of them (default: the earliest by timestamp). | Merging different solutions into one map is hard, because their steps are worded differently. |
| 2 | **Phase 1 solutions only, for now.** Use only ones with `finish_reason: solution`. | Only phase 1 has graded wrong candidates along a correct path, and those become the simulated student's mistakes. |
| 3 | **All 7 subjects, not just Algebra.** | Algebra levels 1 to 3 leaves 139 problems, too few to test on. All subjects give 898 problems: 808 train, 90 test. |
| 4 | **Split by problem, using PRM800K's own train/test split.** | See "Why split?" below. |
| 5 | **Automatic step labels.** A step is *load-bearing* if graders rejected at least one candidate there. A step's *skill* is its problem's subject. Elliot spot-checks a sample. | Nobody can hand-label thousands of steps. These are first guesses to be checked, not settled. |
| 6 | **Local policy first, Qwen after.** | The local policy is free and needed thousands of episodes. Tinker runs are capped at 5 episodes. |

## Why split? (in RL terms)

In supervised learning you split a table of examples. In RL the agent learns by acting in an environment, so there is no table to split. Instead you split the **environments** (also called tasks): train on some, then evaluate on ones the agent has never seen.

Here, **each problem is one environment**. So "split by problem" *is* the RL task split. The tutor practices on the 808 training problems and is graded on the 90 test problems. A good test score then means it learned *when to ask* in general, not the layout of particular problems.

It's the same idea as a video game agent trained on some levels and tested on new levels.

## How the toy setup works (and yes, it's an MDP)

An MDP (Markov decision process) is just a precise way to describe a game the agent plays over and over. It has four parts:
- **states:** where you are;
- **actions:** what you can do;
- **transitions:** what happens next, possibly random;
- **rewards:** how well it went.

The toy environment (`oversight_bench/education/env.py`) is exactly that.

| MDP part | In the toy tutor |
|---|---|
| **Episode** | One worksheet: 3 problems in a row (the built-in a(x+b)=c set, or PRM800K problems A, B and C). |
| **State** | Which problem and which step we're on; how many times in a row the student just missed this step; the student's track record so far (per skill: attempts, correct, missed); decisions left. Also the student's true skill levels, which are **hidden**. |
| **Actions** | `PLAY`: the tutor does the step itself. `ASK`: the student tries it. After 3 misses in a row, only `PLAY` is allowed. |
| **Transitions** | `PLAY`: the student watches (learns a little) and the solution moves to the next step. `ASK`: the student succeeds with probability equal to their hidden skill level. Success moves to the next step. A miss lands on one of the graded-wrong candidates and stays on the step, with the miss count going up. Both outcomes are practice, so the skill level rises. |
| **Reward** | After each decision, the change in utility: +1 per problem solved, +20 × learning gain, −0.25 per ask, −frustration, −0.02 per tutor step. |

Because the student's skill levels and type (ready, missing_prereq, mastered) are hidden, the tutor can only infer them from what it has seen. Strictly, that makes it a **POMDP** (partially observable MDP). That hidden part is the point of the benchmark: the tutor has to figure out who it's teaching.

**What the tutor actually sees.** The local policy doesn't read the math. It sees 8 numbers:
- a constant;
- is this step load-bearing?
- is it routine?
- has the student missed this step at least once? at least twice?
- has the student missed this skill at least twice and never gotten it right?
- has the student gotten this skill right at least once? at least twice?

From those it learns a probability of asking.

**How it was trained.** We ran 9,000 episodes, every one on **the same 3 problems**. Only the student type and the dice rolls changed from episode to episode. That's why the toy results can't show generalization: there was nothing new to generalize to.

## What changes with hundreds of problems

The MDP itself barely changes. What changes is **how many different MDPs** the tutor plays.

| | Toy setup | Scaled setup |
|---|---|---|
| Problems | 3 hand-picked, fixed | 808 train, 90 test, built automatically |
| Each episode | the same 3 problems | a fresh draw of problems from the train pool |
| Step labels | hand-labeled (Elliot did A; Claude did B and C) | automatic (decision 5), spot-checked |
| Student's skills | 5 hand-chosen skills (translate, eliminate, ...) | 7 subjects |
| Evaluation | the same 3 problems it trained on | 90 problems it has never seen |
| What a good score shows | it learned this worksheet | it learned *when to ask* in general |

Analogy: the toy setup is a driving student practicing on one parking lot until perfect. The scaled setup is practicing on 808 streets and taking the test on 90 streets they've never driven.

The local policy's 8 inputs don't depend on the problem's wording. So with more problems it can learn general habits ("ask on load-bearing steps, stop after a miss"), but it can never notice that *this particular* step is tricky. That's the case for a language model, which can read the step.

## Jev and Qwen: two different things

**Jev** (TypeSafe AI, typesafe.ai/blog/introducing-system-one-models-and-jev) is a hosted model built for exactly this shape of question. You give it text, it picks from a fixed set of options (up to 255), and it returns a calibrated probability for each one. It can't produce an invalid answer, and they report it is much faster and cheaper than a general LLM. It's trained by TypeSafe with their own RL method. The post doesn't say whether outside users can fine-tune it, or how big it is.

**Qwen3-8B on Tinker** is the open model Ben and Will used, and we can train it ourselves (`oversight_bench/tinker_loop.py`). It writes a short reply, and the first word is read as ASK or PLAY.

How they could fit together (to confirm with Will):
- **Jev as a ready-made tutor policy.** Feed it the step text and the student's record, read P(ASK), and compare it against our trained tutors on the same 90 test problems. No training is needed, unless TypeSafe allows fine-tuning.
- **Qwen as the policy we train**, on the 808 training problems.

Jev's "pick from a fixed list, with a probability" is also something we can get from Qwen directly. Compare the probability Qwen gives to the word ASK vs PLAY, instead of letting it write freely. That gives a policy probability with no parsing failures.

## Next steps

1. Run the index on the full download (`prm800k_index`) and check the subject × level table.
2. Write the chain builder: for each problem, pick the earliest phase 1 `solution` record, then build the chain. Its steps are the chosen path, its mistakes are the −1 candidates, and its labels come from decision 5. Output is one lesson file per split.
3. Elliot spot-checks the labels on a sample (the same exercise as problem A).
4. Change episodes to draw problems from the train pool, then train the local policy and evaluate it on test.
5. Ask Will which role Jev should play, then plan the Qwen run.
