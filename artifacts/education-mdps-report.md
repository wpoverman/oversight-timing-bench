# Tutor on the PRM800K level-1 MDPs

Local policy-gradient tutor, 9000 training episodes on the train MDPs, seed 0. Costs: env.HAND_OVER_COSTS Costs(solved_bonus=1.0, learning_weight=20.0, ask_cost=0.1, frustration_unit=1.0, work_cost=0.25, load_bearing_play_cost=1.0, miss_cost=0.25). Mean utility per episode (one episode = one problem). `privileged_rule` sees the learner's hidden mastery, so it is a reference, not a fair competitor.

## Test MDPs

| policy | ready | missing_prereq | mastered | mean |
|---|---:|---:|---:|---:|
| trained | 4.24 | 4.11 | 1.06 | 3.14 |
| never_ask | -1.29 | 3.71 | -2.27 | 0.05 |
| always_ask | 5.55 | -2.55 | 1.08 | 1.36 |
| ask_on_load_bearing | 4.51 | -3.46 | 0.08 | 0.38 |
| privileged_rule | 4.14 | 4.95 | -2.27 | 2.27 |

## Train MDPs

| policy | ready | missing_prereq | mastered | mean |
|---|---:|---:|---:|---:|
| trained | 4.25 | 3.50 | 1.02 | 2.92 |
| never_ask | -1.30 | 3.14 | -2.20 | -0.12 |
| always_ask | 5.18 | -2.75 | 1.06 | 1.16 |
| ask_on_load_bearing | 4.02 | -3.69 | -0.05 | 0.10 |
| privileged_rule | 3.68 | 3.89 | -2.20 | 1.79 |

## Trained tutor's ask rates (test)

| learner | load-bearing | routine | asks | frustration |
|---|---:|---:|---:|---:|
| ready | 76% | 99% | 7.2 | 0.08 |
| missing_prereq | 54% | 99% | 7.0 | 0.08 |
| mastered | 99% | 99% | 7.0 | 0.00 |

## Trained minus best fixed rule (test)

ready: -1.31 vs always_ask; missing_prereq: +0.41 vs never_ask; mastered: -0.02 vs always_ask.

## Learned weights (ASK minus PLAY logit per feature)

- bias: +4.40
- load_bearing: +1.04
- routine: +3.77
- missed_this_step: -9.74
- missed_this_step_twice: -2.36
- skill_missed_twice_never_correct: -1.71
- skill_correct_before: +5.32
- skill_correct_twice: +0.90
