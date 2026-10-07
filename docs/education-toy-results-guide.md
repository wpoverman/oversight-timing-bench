# How to read the toy tutoring results

This walks through [artifacts/education-report-prm800k.md](../artifacts/education-report-prm800k.md), the run on the three PRM800K problems (pencils, a+b=8, treeks). The built-in report ([artifacts/education-report.md](../artifacts/education-report.md)) has the same layout.

## The big table: one row = one tutor meeting one kind of student

Each row answers: *if this tutor teaches this kind of student the whole worksheet, how does it go on average?* To fill in a row, I ran 200 fresh episodes (each one is the full three-problem worksheet with new dice rolls for the student's attempts) and averaged the results.

Think of it like a taste test. Each row is one chef (the policy) cooking for one kind of customer (the learner), and the numbers are the average review across 200 meals.

### The first column: who the tutor is (the policy)

| Policy | What it does | Why it's in the table |
|---|---|---|
| `never_ask` | Does every step itself. The student only watches. | The "lecture" baseline. |
| `always_ask` | Hands every step to the student, until the 3-miss limit forces it to step in. | The opposite extreme. |
| `ask_on_load_bearing` | Asks on exactly the steps we flagged load-bearing and does the rest. Keeps asking after misses until the limit. | Tests whether the labels alone are a good policy. |
| `teacher_rule` | Same as above, but takes over after 2 misses in a row. | A sensible rule a human teacher might write. |
| `policy_gradient (9000 episodes)` | The trained tutor. It practiced on 9,000 worksheets and only sees what a real tutor could see. | The thing we're actually studying. |
| `privileged_rule (sees mastery)` | A rule that cheats: it can read the student's hidden skill levels. | A reference for what "knowing the student" is worth. It is not the best possible tutor, just a well-informed rule. |

### The second column: who the student is (the learner)

The tutor is never told this. All three students look identical at the start.

| Learner | Hidden truth |
|---|---|
| `ready` | Has the background and is about halfway to knowing the load-bearing skills (translate, eliminate, substitute). Practice helps a lot. |
| `missing_prereq` | Same as ready, except it can't eliminate yet: it gets elimination right only 5% of the time. Watching the tutor do elimination a few times fills the gap. |
| `mastered` | Already knows everything (97%). Practice adds almost nothing. |

### The other columns: how it went

| Column | Meaning | Good is |
|---|---|---|
| **Utility** | The overall score, combining everything below: **+1** per problem solved, **+20 × learning gain**, **−0.25** per ask, **−frustration**, **−0.02** per step the tutor does. The weights are placeholders until the team decides on them. | Higher |
| **Learning gain** | How much more likely the student is, after the worksheet, to solve a *new* problem of this type alone. 0.10 means +10 percentage points. A new problem needs every skill to work, so this is the product of the student's skill levels. | Higher |
| **Asks** | Average number of times per worksheet the student was asked to try a step. Retries count. | Depends |
| **Frustration** | Penalty points for repeated misses on the same step: 0 for the first miss, 1 for the second, 2 for the third, then the tutor must step in. | Lower |
| **Ask rate, load-bearing** | Of all the decisions the tutor made at load-bearing steps, the fraction where it asked. Retries are separate decisions, so a forced takeover after 3 misses pulls this below 1.00. | Depends |
| **Ask rate, routine** | The same thing for routine steps. | Usually near 0 |

### Three rows worked through

**`never_ask` + `ready` = 4.44.** The tutor did all 29 steps, so all 3 problems were solved (+3). The student learned a little from watching: its chance of solving a new problem went from 0.11 to 0.21, a gain of 0.10 (×20 = +2.0). The tutor's 29 steps cost 0.58. Total: 3 + 2.0 − 0.58 ≈ 4.44.

**`always_ask` + `missing_prereq` = −0.48.** The surprise: this student learned the *most* of any row (learning gain 0.74, from 0.01 to 0.75). Each time it missed elimination 3 times, the tutor had to step in, and watching filled the missing prerequisite. But that took 38.6 asks (−9.66) and a lot of frustration (−8.53), which ate the +14.8 from learning. Lots of learning, but at too high a price.

**`policy_gradient` + `mastered` = 0.72, vs 3.11 for `never_ask`.** This is the trained tutor's main weakness. The mastered student gains almost nothing from practice, so every ask is pure cost. The tutor still asks on 99% of load-bearing steps because it can't tell this student apart from the ready one.

### What the big table says overall

1. **No fixed rule wins for every student.** `never_ask` is best for the mastered student and worst for the ready one. The tutor's choice has to depend on who it's teaching, and that's the point of the benchmark.
2. **The trained tutor beats every honest rule for the ready student (9.57) and the student missing the prerequisite (9.61).** It nearly ties the cheating rule for the second one (9.62).
3. **It hasn't learned to recognize the mastered student yet.** A mastered student never misses, and that's the clue it should be picking up on.

## Second table: branch labels at the first load-bearing step

This is how the benchmark decides the "right answer" at one moment. Like a save game: at step A2 (writing the equations), I save the game, play it once with the tutor **asking** and once with the tutor **doing it**, finish both the same way (with `teacher_rule`), and compare final scores. I repeat this 128 times with the same dice in both copies, so the only difference is the one choice.

| Column | Meaning |
|---|---|
| **Label** | ASK if asking clearly scored higher, PLAY if doing it clearly scored higher, TIE if we can't tell. |
| **Advantage of asking** | The average score difference (ask minus do-it). Positive favors asking. |
| **Standard error** | How unsure that average is. The label is ASK or PLAY only when the advantage is more than 2 standard errors from zero. |

At A2 it's TIE for the ready student and the one missing the prerequisite (they only differ on *elimination*, and A2 is translating), and PLAY for the mastered student.

## Third table: labels on retries

The same save-game trick at A3, the first elimination step, after the student has already missed it 0, 1 or 2 times.

| Learner | 0 misses | 1 miss | 2 misses |
|---|---|---|---|
| ready | TIE (+0.18) | TIE (−0.20) | PLAY (−0.48) |
| missing_prereq | PLAY (−1.54) | PLAY (−1.13) | PLAY (−2.09) |
| mastered | PLAY (−0.23) | PLAY (−0.24) | not reached |

Read across a row to see how the right call changes as misses pile up. For the ready student, asking a third time is clearly worse. For the student missing the prerequisite, doing it yourself is right from the start. "Not reached" means the mastered student almost never misses twice in a row, so I couldn't build that situation.

## Check yourself

1. In `never_ask` + `mastered` the utility is 3.11 but the learning gain is only 0.03. Where does most of the 3.11 come from?
2. `always_ask` + `missing_prereq` has the highest learning gain in the table but a negative utility. Which two columns explain the gap?
3. At A3 the ready student's label goes from TIE to PLAY after two misses. In plain words, what is that telling a tutor?
