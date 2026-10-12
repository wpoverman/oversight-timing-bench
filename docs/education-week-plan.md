# Education track: plan for the week of Oct 9, 2026

Based on Will's asks at the Oct 8 meeting: turn about 40 PRM800K problems into MDPs, RL-train on 20 to 30, and test on the 10 to 20 held out. The tutor doing a step should cost more than handing it to the student, and a student miss should carry a cost. Tinker runs can go to 20 episodes, or use a small local model.

The earlier toy runs (the a(x+b)=c worksheet and problems A, B, C) are archived in `artifacts/archive/education-toy/` and `docs/archive/`.

## To do

- [x] **Build the 40 MDPs.** 42 level-1 problems with recorded mistakes, split by a fixed shuffle into 32 train (232 steps) and 10 test (69 steps). Code: `oversight_bench/education/prm800k_mdps.py`. Data: `oversight_bench/education/data/prm800k_mdps_{train,test}.json`.
- [x] **Add the new costs.** `env.HAND_OVER_COSTS`: ASK 0.1, PLAY on a routine step 0.25, PLAY on a load-bearing step 1.0, and 0.25 per miss on top of frustration. These are placeholders. The old toy costs are unchanged.
- [x] **Label the load-bearing steps (Elliot).** Done Oct 12: Elliot labeled 6 problems, Claude filled the other 36 (`Research/prm800k_mdps_labels_filled.csv`), Elliot approved. 90 y, 211 n. Fill `load_bearing` with y or n on all 301 rows of `Research/prm800k_mdps_labels.csv`, then run:
  `uv run python -m oversight_bench.education.prm800k_mdps apply ../prm800k_mdps_labels.csv`
  The labels also set the simulated student's skill: it's shaky (about 50%) on steps marked y and near-certain on steps marked n.
- [x] **Train the local tutor.** Done Oct 12, report in `artifacts/education-mdps-report.md`: held-out mean 3.14 for the trained tutor vs 1.36 for the best fixed rule (always_ask). Train on the 32 training MDPs and evaluate on the 10 held-out ones, against never-ask, always-ask and ask-on-load-bearing, for each student type (ready, missing_prereq, mastered).
  Ready to run once labels are in (about 4 seconds): `uv run python -m oversight_bench.education.prm800k_mdps run --out artifacts/education-mdps-report.md`
  - Headline result: does the trained tutor beat the best fixed rule on problems it never saw?
  - Also report the train-vs-test gap.
  - This doubles as the sanity check, since the fixed rules are scored too. With the new costs, no single fixed rule should win for every student type. If one does, adjust the costs.
- [ ] **Qwen on Tinker, 20 episodes.** Same split, same comparison. Report the learning curve and the held-out score next to the local tutor's. Alternative: fine-tune a small local model.
- [ ] **Post to Slack.** The cost table, the fixed-rule table, and one chart comparing held-out scores for the local tutor and Qwen.

## Stretch

- [ ] Rerun the local tutor with a few load-bearing PLAY costs (for example 0.5, 1, 2) to check the result holds across reasonable weights.

## Not this week

- Jev (Will's #2).
- Having the fine-tuned model take the actions itself instead of only choosing ASK or PLAY (Will's #1, a bigger change; Ben is starting it on the migration side).
