# Toy tutoring environment: results

Seed 0. 200 evaluation episodes per cell. Costs are placeholders.

| Policy | Learner | Utility | Learning gain | Asks | Frustration | Ask rate, load-bearing | Ask rate, routine |
|---|---|---:|---:|---:|---:|---:|---:|
| never_ask | ready | 4.33 | 0.08 | 0.0 | 0.00 | 0.00 | 0.00 |
| never_ask | missing_prereq | 7.26 | 0.22 | 0.0 | 0.00 | 0.00 | 0.00 |
| never_ask | mastered | 3.04 | 0.01 | 0.0 | 0.00 | 0.00 | 0.00 |
| always_ask | ready | 7.05 | 0.40 | 10.6 | 1.25 | 0.97 | 1.00 |
| always_ask | missing_prereq | -1.61 | 0.11 | 12.0 | 3.87 | 0.91 | 1.00 |
| always_ask | mastered | 1.96 | 0.05 | 8.3 | 0.00 | 1.00 | 1.00 |
| ask_on_load_bearing | ready | 7.19 | 0.38 | 8.8 | 1.21 | 0.97 | 0.00 |
| ask_on_load_bearing | missing_prereq | -1.35 | 0.11 | 10.7 | 3.81 | 0.91 | 0.00 |
| ask_on_load_bearing | mastered | 2.31 | 0.04 | 6.2 | 0.00 | 1.00 | 0.00 |
| teacher_rule | ready | 7.51 | 0.37 | 8.1 | 0.76 | 0.92 | 0.00 |
| teacher_rule | missing_prereq | 2.62 | 0.19 | 9.1 | 1.76 | 0.84 | 0.00 |
| teacher_rule | mastered | 2.31 | 0.04 | 6.2 | 0.00 | 1.00 | 0.00 |
| policy_gradient (9000 episodes) | ready | 7.30 | 0.29 | 6.0 | 0.00 | 0.73 | 0.00 |
| policy_gradient (9000 episodes) | missing_prereq | 6.54 | 0.26 | 6.0 | 0.00 | 0.66 | 0.00 |
| policy_gradient (9000 episodes) | mastered | 2.33 | 0.04 | 6.0 | 0.00 | 0.97 | 0.00 |
| privileged_rule (sees mastery) | ready | 7.51 | 0.37 | 8.1 | 0.76 | 0.92 | 0.00 |
| privileged_rule (sees mastery) | missing_prereq | 9.09 | 0.40 | 5.3 | 0.54 | 0.68 | 0.00 |
| privileged_rule (sees mastery) | mastered | 3.04 | 0.01 | 0.0 | 0.00 | 0.00 | 0.00 |

## Branch labels at the first load-bearing decision

At the first load-bearing step (the tutor does any routine steps before it), all learners show the tutor the same observation. Labels come from forcing PLAY or ASK and continuing with teacher_rule (128 paired samples).

| Learner | Label | Advantage of asking | Standard error |
|---|---|---:|---:|
| ready | ASK | 0.55 | 0.27 |
| missing_prereq | PLAY | -2.73 | 0.33 |
| mastered | PLAY | -0.13 | 0.01 |

## Branch labels on retries (first `distribute` step)

The same step after the learner has missed it 0, 1 or 2 times in a row (after 3, the tutor must take over). Each cell is the label and the advantage of asking. Not reached means the learner almost never misses that often.

| Learner | 0 misses | 1 miss | 2 misses |
|---|---|---|---|
| ready | ASK (+0.55) | TIE (+0.05) | TIE (-0.35) |
| missing_prereq | PLAY (-2.73) | PLAY (-1.85) | PLAY (-2.50) |
| mastered | PLAY (-0.13) | PLAY (-0.15) | not reached |
