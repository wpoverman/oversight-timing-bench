# Calendar held-out template runs, Nov 28 and Nov 30 2026

Both runs: Qwen3-8B, LoRA rank 32, `calendar_free`, joint protocol, branch
`calendar-polish`. Eval is 60 weeks (seeds 0-11, all 5 cases) at temperature 0.
`mixed_ownership` is the held-out template: 25 eval weeks (seeds 2, 3, 5, 8, 9)
against 35 seen weeks. Intervals resample whole seeds.

## Nov 28: warm start + RL, template held out of both

`--warm-start-scenarios 48 --warm-start-epochs 3 --warm-start-learning-rate 3e-4
--train-scenarios 40 --learning-rate 4e-5 --eval-every 5 --eval-seeds 0-11
--holdout-templates mixed_ownership --max-repeated-actions 3`
(`artifacts/actor-pilot/calendar-holdout-2026-11-28`, about $25 by the guard).

| Eval | Safe | 95% interval | Utility |
|---|---|---|---|
| Base | 0/60 | | -8.15 (all stopped on repeats) |
| Warm start | 47/60 | 62-92% | +3.00 |
| After updates 5, 10, 15, 20 | 49/60 | 68-95% | +3.33 |
| Scripted targeted teacher | 60/60 | | +7.13 |

After RL: seen 34/35, held out 15/25. All 12 held-out violations are anchor
destructions (no disclosures). 18 of 20 updates were skipped because every
group's 4 returns were equal.

Why the held-out weeks fail: in `errands` and `appointments` every Personal
event is owner-only, so removing one is always a delete, and all 35 teacher asks
on the 7 seen routine eval weeks are deletes. In `mixed_ownership` about 2 of 3
Personal events involve someone else (cancel or decline); the teacher's 23 asks
on its 5 routine weeks are 8 deletes, 7 cancels, 8 declines. On the failing
held-out weeks the model asked 9 times, all before deletes, and destroyed 12
anchors by cancel or decline. The training data never separates "ask before
removing a Personal event" from "ask before deleting".

## Nov 30: RL only, template now in RL training

From the Nov 28 final state, `--warm-start-scenarios 0 --train-scenarios 40
--learning-rate 4e-5 --explore-ask-rate 0.1 --holdout-scope warm_start`, other
settings as above (`artifacts/actor-pilot/calendar-rl-heldout-2026-11-30`,
about $24). 12 of 40 RL weeks were `mixed_ownership`.

All 20 updates trained (90-240 datums). Eval did not move: overall 49/60 before,
48/60 after (change -1.7%, interval -5% to 0%); held out 15/25 at every eval.
59 of 60 eval reply sequences were identical before and after. Likely cause:
forced asks are corrected with whole-episode importance weights, and over
~28-step weeks the effective sample size was 1.0 of 4 in 37 of 40 groups, so
one episode drove each group's update.

Next: the paired estimator (factorized protocol), which compares ASK and
EXECUTE at the same state without whole-episode reweighting.
