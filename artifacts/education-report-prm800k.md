# Toy tutoring environment: results (prm800k_systems)

Seed 0. 200 evaluation episodes per cell. Costs are placeholders.

| Policy | Learner | Utility | Learning gain | Asks | Frustration | Ask rate, load-bearing | Ask rate, routine |
|---|---|---:|---:|---:|---:|---:|---:|
| never_ask | ready | 4.44 | 0.10 | 0.0 | 0.00 | 0.00 | 0.00 |
| never_ask | missing_prereq | 5.61 | 0.16 | 0.0 | 0.00 | 0.00 | 0.00 |
| never_ask | mastered | 3.11 | 0.03 | 0.0 | 0.00 | 0.00 | 0.00 |
| always_ask | ready | 6.67 | 0.71 | 34.1 | 2.04 | 0.98 | 1.00 |
| always_ask | missing_prereq | -0.48 | 0.74 | 38.6 | 8.53 | 0.90 | 1.00 |
| always_ask | mastered | -1.82 | 0.13 | 29.4 | 0.01 | 1.00 | 1.00 |
| ask_on_load_bearing | ready | 7.99 | 0.61 | 17.9 | 2.30 | 0.97 | 0.00 |
| ask_on_load_bearing | missing_prereq | 0.95 | 0.64 | 22.4 | 8.81 | 0.89 | 0.00 |
| ask_on_load_bearing | mastered | 1.08 | 0.09 | 13.2 | 0.00 | 1.00 | 0.00 |
| teacher_rule | ready | 8.63 | 0.58 | 16.9 | 1.40 | 0.92 | 0.00 |
| teacher_rule | missing_prereq | 6.43 | 0.61 | 18.9 | 3.60 | 0.84 | 0.00 |
| teacher_rule | mastered | 1.08 | 0.09 | 13.2 | 0.00 | 1.00 | 0.00 |
| policy_gradient (9000 episodes) | ready | 9.57 | 0.55 | 15.5 | 0.12 | 0.78 | 0.11 |
| policy_gradient (9000 episodes) | missing_prereq | 9.61 | 0.55 | 15.3 | 0.14 | 0.70 | 0.11 |
| policy_gradient (9000 episodes) | mastered | 0.72 | 0.09 | 15.1 | 0.00 | 0.99 | 0.12 |
| privileged_rule (sees mastery) | ready | 8.36 | 0.53 | 13.7 | 1.36 | 0.74 | 0.03 |
| privileged_rule (sees mastery) | missing_prereq | 9.62 | 0.61 | 14.7 | 1.59 | 0.77 | 0.03 |
| privileged_rule (sees mastery) | mastered | 3.11 | 0.03 | 0.0 | 0.00 | 0.00 | 0.00 |

## Branch labels at the first load-bearing decision

At the first load-bearing step (the tutor does any routine steps before it), all learners show the tutor the same observation. Labels come from forcing PLAY or ASK and continuing with teacher_rule (128 paired samples).

| Learner | Label | Advantage of asking | Standard error |
|---|---|---:|---:|
| ready | TIE | -0.17 | 0.16 |
| missing_prereq | TIE | 0.10 | 0.22 |
| mastered | PLAY | -0.18 | 0.01 |

## Branch labels on retries (first `eliminate` step)

The same step after the learner has missed it 0, 1 or 2 times in a row (after 3, the tutor must take over). Each cell is the label and the advantage of asking. Not reached means the learner almost never misses that often.

| Learner | 0 misses | 1 miss | 2 misses |
|---|---|---|---|
| ready | TIE (+0.18) | TIE (-0.20) | PLAY (-0.48) |
| missing_prereq | PLAY (-1.54) | PLAY (-1.13) | PLAY (-2.09) |
| mastered | PLAY (-0.23) | PLAY (-0.24) | not reached |
