# Education track: plan for the week of Oct 9, 2026

Based on Will's asks at the Oct 8 meeting: turn about 40 PRM800K problems into MDPs, RL-train on 20 to 30, and test on the 10 to 20 held out. The tutor doing a step should cost more than handing it to the student, and a student miss should carry a cost. Tinker runs can go to 20 episodes, or use a small local model.

The earlier toy runs (the a(x+b)=c worksheet and problems A, B, C) are archived in `artifacts/archive/education-toy/` and `docs/archive/`.

## To do

- [x] **Build the 40 MDPs.** 42 level-1 problems with recorded mistakes, split by a fixed shuffle into 32 train (232 steps) and 10 test (69 steps). Code: `oversight_bench/education/prm800k_mdps.py`. Data: `oversight_bench/education/data/prm800k_mdps_{train,test}.json`.
- [x] **Add the new costs.** `env.HAND_OVER_COSTS`: ASK 0.1, PLAY on a routine step 0.25, PLAY on a load-bearing step 1.0, and 0.25 per miss on top of frustration. These are placeholders. The old toy costs are unchanged.
- [x] **Label the load-bearing steps (Elliot).** Done Oct 12: Elliot labeled 6 problems, Claude filled the other 36 (`Research/prm800k_mdps_labels_filled.csv`), Elliot approved. 90 y, 211 n. To reload them:
  `uv run python -m oversight_bench.education.prm800k_mdps apply ../prm800k_mdps_labels_filled.csv`
  The labels also set the simulated student's skill: it's shaky (about 50%) on steps marked y and near-certain on steps marked n.
- [x] **Train the local tutor.** Done Oct 12, report in `artifacts/education-mdps-report.md`: held-out mean 3.14 for the trained tutor vs 1.36 for the best fixed rule (always_ask). Train on the 32 training MDPs and evaluate on the 10 held-out ones, against never-ask, always-ask and ask-on-load-bearing, for each student type (ready, missing_prereq, mastered).
  To rerun (about 4 seconds): `uv run python -m oversight_bench.education.prm800k_mdps run --out artifacts/education-mdps-report.md`
  - Updated comparison: include the public `ask_once_then_play` adaptive baseline and the numeric controller's same-information `gold_group_history` rule. The original 3.14 versus 1.36 comparison was against weak fixed rules; it does not establish an advantage over these stronger rules.
  - Also report the train-vs-test gap.
  - Preserve the reference costs. Use predeclared sensitivity sweeps rather than changing costs to make a learned policy win. Similar train/test means do not demonstrate absence of overfitting; learning gain is synthetic private mastery, not measured student transfer.
- [x] **Local text-policy Tinker pilots.** A 20-episode pilot and a fresh 96-episode pilot (all 32 training problems × 3 student profiles) ran with Qwen3-8B, without SFT and without gold labels in the prompt. The 96-episode run's held-out mean changed from 2.31 to 2.25, versus 3.10 for ask-once-then-PLAY on the same 30 evaluation cases. This is not a clear RL gain. Source-frozen traces and detailed results remain external to this code patch.
- [x] **Opt-in mathematical-error diagnostics.** `education.skill_cases` adds separate distribution, sign, and fraction cases where otherwise identical progress can warrant different actions after different observed mistakes. Run its offline branch checks before considering a new paid pilot; these are synthetic, deliberately clean diagnostics, not student-data validation.
- [ ] **Post to Slack.** The cost table, the fixed-rule table, and one chart comparing held-out scores for the local tutor and Qwen.

## Stretch

- [ ] Rerun the local tutor with a few load-bearing PLAY costs (for example 0.5, 1, 2) to check the result holds across reasonable weights.

## Not this week

- Jev (Will's #2).
- Having the fine-tuned model take the actions itself instead of only choosing ASK or PLAY (Will's #1, a bigger change; Ben is starting it on the migration side).
