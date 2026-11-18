# PRM800K from the ground up

How the dataset is organized, what one record looks like, and what it means for the tutor. All counts below come from the full download (github.com/openai/prm800k, pulled Oct 7, 2026), counted directly from the files.

## 1. The one-paragraph version

OpenAI took the MATH competition problems and had a model (GPT-4) write step-by-step solutions. Then humans graded **every step**: +1 good, 0 okay but no progress, −1 wrong. That's 800,000 step grades, which is where the name comes from (PRM = "process reward model", a model that grades the process rather than just the final answer).

Analogy: MATH is the **textbook**, with problems and an answer key. The model is a **student** doing homework. The human labelers are **teachers marking every line with a red pen**. PRM800K is the pile of marked homework.

## 2. What's in the folder

```
prm800k/                      (the clone)
├── README.md                 the official field-by-field description
└── prm800k/
    ├── math_splits/          the textbook: problems + subject + level + train/test
    │   ├── train.jsonl         12,000 problems
    │   └── test.jsonl             500 problems
    ├── data/                 the marked homework: one graded solution per line
    │   ├── phase1_train.jsonl     949 solutions   (8 MB)
    │   ├── phase1_test.jsonl      106 solutions   (1 MB)  ← where problems A, B, C came from
    │   ├── phase2_train.jsonl  97,782 solutions (456 MB)
    │   └── phase2_test.jsonl    2,762 solutions  (12 MB)
    ├── grading/              code for checking if an answer is right (handles 1/2 vs \frac12)
    ├── instructions/         the PDFs the labelers were given, one per phase
    ├── eval/                 code for the paper's experiments (not needed)
    └── img/                  a screenshot of the labeling interface
```

`.jsonl` means "JSON Lines": a text file where **every line is one complete JSON object**. You can't open it as one big JSON. You read it one line at a time.

## 3. `math_splits/`: the textbook

One line is one MATH problem. A real line from `test.jsonl` (solution shortened):

```json
{"problem": "Convert the point $(0,3)$ in rectangular coordinates to polar coordinates. ...",
 "solution": "We have that $r = \\sqrt{0^2 + 3^2} = 3.$ ... $\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}.$",
 "answer": "\\left( 3, \\frac{\\pi}{2} \\right)",
 "subject": "Precalculus",
 "level": 2,
 "unique_id": "test/precalculus/807.json"}
```

| Field | Meaning |
|---|---|
| `problem` | The question, in LaTeX. |
| `solution` | The official worked solution from MATH, written by a person. Correct, but one block of prose, not split into steps. |
| `answer` | The final answer. |
| `subject` | One of 7: Algebra, Counting & Probability, Geometry, Intermediate Algebra, Number Theory, Prealgebra, Precalculus. |
| `level` | Difficulty, 1 (easy) to 5 (hard). |
| `unique_id` | The problem's id in the original MATH dataset. `test/...` here means it came from MATH's *original* test set, not PRM800K's. |

**The split is unusual.** MATH originally had 7,500 train and 5,000 test problems. OpenAI moved 4,500 of the test problems into training and kept only 500 as their test set. That's why a `unique_id` can start with `test/` but sit in `train.jsonl`. The 500 are often called "MATH500".

## 4. `data/`: the marked homework

One line is **one graded solution**. Many lines can be about the same problem (phase 2 averages 9 solutions per problem). The data files don't contain subject or level, so to get those you match the problem text against `math_splits` (that's what our index script does).

### The shape of one record

```
record
├── labeler, timestamp            who graded it and when
├── generation                    phase 2 only: which round of collection (null in phase 1)
├── is_quality_control_question   phase 2: a solution shown to every labeler to check them
├── is_initial_screening_question phase 2: one of 30 tryout questions for new labelers
├── question
│   ├── problem                   the problem text
│   ├── ground_truth_answer       the correct answer
│   └── (phase 2 only) ground_truth_solution, pre_generated_steps,
│                      pre_generated_answer, pre_generated_verifier_score
└── label
    ├── steps: [ step, step, ... ]
    │     step
    │     ├── completions: [ {text, rating, flagged}, ... ]   candidate next steps, each graded
    │     ├── human_completion: {text, ...} or null           phase 1: a labeler-written step
    │     └── chosen_completion: index or null                which candidate the solution continued with
    ├── total_time                milliseconds the labeler spent
    └── finish_reason             how grading ended (below)
```

The key idea is **one step = a menu of candidates**. At each step the model proposed one or more possible next lines (`completions`), and each got a rating. `chosen_completion` says which one the solution actually continued with. If it's `null`, either a labeler wrote their own step (`human_completion`) or the solution stopped here.

To get the solution as a list of lines, the README gives this recipe:

```python
path = [
    step["human_completion"]["text"]
    if step["chosen_completion"] is None
    else step["completions"][step["chosen_completion"]]["text"]
    for step in record["label"]["steps"]
]
```

(It breaks on a step where both are null, which is the last step of a stopped solution.)

### `finish_reason`: how grading ended

| Value | Meaning |
|---|---|
| `solution` | Grading reached a step with the **correct** final answer. |
| `found_error` | Phase 2 only. The labeler hit a wrong step and stopped there. |
| `give_up` | The labeler got stuck or ran out of time. The last step is usually empty. |
| `bad_problem` | The labeler reported the problem as broken. |

## 5. Phase 1 vs phase 2: two different grading styles

This is the part that's easy to get confused by. The two phases look the same on disk but were collected very differently.

### Phase 1: the teacher steers

The model proposed several candidate next steps. The labeler graded all of them, **picked a good one**, and the model continued from there. If every candidate was wrong, the labeler **wrote the correct step themselves**. So a phase 1 solution is steered toward a correct path, with lots of graded wrong turns along the way.

Real example, problem A (pencils, `phase1_test.jsonl`), first three steps:

```
step 1   * [+1] Let's call the price of a pencil p and the price of a jumbo eraser e. ...
step 2     [-1] The first equation is 3p + e = 124, and the second equation is 5p + e = 182.
           [-1] The first equation is 3p+e=124, and the second is 5p+e=182.
           [-1] The first equation is 3p + e = 124.
           [-1] The first equation is $3p+e=124$. The second equation is $5p+e=182$.
           [-1] The first equation is $3p+e=124$.
           [grader] We have $3p+e=1.24$ and $5p+e=1.82$.     ← all 5 were wrong, so a person wrote one
step 3   * [+1] To solve this system, let's subtract the first equation from the second ...
...
finish_reason: solution
```

(`*` marks the chosen candidate.) The five −1 candidates at step 2 all make the same mistake, treating dollars as cents. That's exactly what we turned into the simulated student's mistakes.

### Phase 2: the teacher marks a finished paper

Here the model wrote a **whole solution first** (`question.pre_generated_steps`). The labeler graded it line by line and **stopped at the first wrong line** (`found_error`). Only at that wrong line did the model propose alternatives to grade. And the solutions weren't random: OpenAI used its best grader model so far to pick solutions that *looked* convincing but were likely wrong, because those are the most useful to label.

Real example (`phase2_test.jsonl`):

```
problem: If t(x) = 3 - g(x) and g(x) = sqrt(x), then what is t(g(16))?     answer: 1

pre_generated_steps (the model's full solution, answer -1, wrong):
  1. To find t(g(16)), I need to plug in 16 for x in g(x), then plug the result into t(g).
  2. So, first I find g(16) = sqrt(16) = 4.
  3. Then I plug in 4 for g in the expression for t(g) = 3 - g.
  4. So, t(g(16)) = t(4) = 3 - 4 = -1.
  5. # Answer  -1

label.steps (what the labeler graded):
step 1   * [ 0] To find t(g(16)), I need to plug in 16 ...          (fine, no progress)
step 2   * [+1] So, first I find g(16) = sqrt(16) = 4.
step 3     [-1] Then I plug in 4 for g in the expression for t(g) = 3 - g.   ← the model's line: wrong
           [-1] Then, I plug in 4 for g in t(g) = 3 - g.                    ← alternatives, only here
           [-1] Then, I plug in 4 for g in the expression for t(g) = 3 - g.
           [+1] Then, I find t(4) = 3 - g(4). But I already know g(4) = 2 ...
finish_reason: found_error        (steps 4 and 5 were never graded)
```

Note that `label.steps` is shorter than `pre_generated_steps`, because grading stopped at step 3.

### Side by side

| | Phase 1 | Phase 2 |
|---|---|---|
| Solutions (train + test) | 949 + 106 | 97,782 + 2,762 |
| Problems covered | 903 + 101 | 10,827 + 458 |
| Labelers | a handful | hundreds |
| Who decides the path | the labeler, step by step | the model, written in advance |
| Candidates per step | about 3 on average | mostly 1 (alternatives only at the first error) |
| Labeler-written steps | yes (2,341 in train) | never |
| How it usually ends | `solution` (808 of 949 in train) | `found_error` (82,003 of 97,782 in train) |
| Ends with a correct answer | 85% | 12% |
| Typical graded length | 12 to 16 steps | 6 steps (stops at the first error) |

## 6. How the files relate

- **11,292 different problems** appear across the four data files. That's out of the 12,500 in `math_splits`.
- **Phase 1 problems are a subset of phase 2's.** 896 of the 903 phase 1 train problems and all 101 phase 1 test problems also show up in phase 2.
- **Train and test never mix.** `*_test.jsonl` only uses problems from `math_splits/test.jsonl` (458 of the 500), and `*_train.jsonl` only uses training problems.
- **Some rows repeat on purpose.** In phase2_train, 12,654 rows are tryout questions and 8,097 are quality-control questions. Both are the same few problems shown to many labelers, so filter them out before counting problems.
- **A few problems don't match `math_splits`** (10 problems, 3,854 phase 2 rows), probably because their text was edited slightly. Our index lists them under `unmatched/...`.

Problems with at least one graded solution (tryout and QC rows removed):

| Subject | L1 | L2 | L3 | L4 | L5 | All |
|---|---:|---:|---:|---:|---:|---:|
| Algebra | 306 | 516 | 632 | 656 | 703 | 2,813 |
| Counting & Probability | 83 | 196 | 232 | 250 | 372 | 1,133 |
| Geometry | 39 | 97 | 141 | 175 | 377 | 829 |
| Intermediate Algebra | 103 | 285 | 480 | 571 | 685 | 2,124 |
| Number Theory | 77 | 221 | 311 | 326 | 466 | 1,401 |
| Prealgebra | 186 | 443 | 422 | 380 | 348 | 1,779 |
| Precalculus | 105 | 267 | 272 | 270 | 286 | 1,200 |

8,449 of these problems have at least one solution graded all the way to a correct answer. 898 have one from phase 1.

## 7. Gotchas

- **"Correct answer" needs the grader.** `29` vs `29 cents`, `\frac 59` vs `\dfrac{5}{9}`, and `10,\!080` vs `10080` are all the same answer. Use `prm800k/grading/grader.py` (`grade_answer(given, truth)`) rather than comparing strings.
- **`human_completion` is an object**, not a string (`{"text": ..., "rating": null, "source": "human", ...}`), even though the README example shows otherwise.
- **`completions` can be `null`** on the last step of a `give_up` solution.
- **A few candidates have `rating: null`** (about 1 in 50 in phase 1). Treat them as unrated.
- **Every `found_error` solution ends on a step with `chosen_completion: null`** and no human completion (all 84,080 of them). That's the wrong step where grading stopped, not a missing step.

## 8. What this means for the tutor

Recall how we built problems A, B and C (`oversight_bench/education/prm800k.py`):

| PRM800K | Tutor environment |
|---|---|
| a solution's chosen path | the tutor's path: one state per step |
| the −1 candidates at a step | what a student's miss looks like at that step (the pitfalls) |
| `ground_truth_answer` | the goal |
| (nothing) | skill tags and load-bearing labels added by this project, separately from PRM800K's correctness ratings |

The current level-1 annotation sheet mixes person-attributed and model-attributed
labels; the hard and mixed sets contain model drafts. They are not all
hand-labeled teacher judgments. See the
[dataset provenance](../../oversight_bench/education/data/README.md) for counts and
the status of the second-model disagreement review.

So we need, per problem, **one correct path** plus **wrong candidates** along it. The two phases give that in different amounts:

- **Phase 1 `solution` records** are the best fit: a correct path with many graded wrong turns. But they only cover 898 problems.
- **Phase 2 `solution` records** cover far more problems with a correct path, but almost never have wrong candidates: alternatives were only collected at an error, so only 39 of the 12,252 have any. A chain built from one would have a student who never makes a recognizable mistake.
- **Phase 2 `found_error` records** don't give a full path, but they show **where solutions go wrong**. With about 9 solutions per problem, the steps where many of them break are good candidates for load-bearing. That's a way to get importance labels without hand-labeling.

For a first slice, Algebra levels 1 to 3 has 1,454 problems. 1,334 of them have a correct solution, but only 139 have a phase 1 correct solution, and 63 are in the test split. So the choice of phase decides how big the slice can be. Using phase 2 means we need another source of wrong steps for the simulated student.

## 9. Looking at it yourself

From the oversight-timing-bench folder:

```bash
uv run python -m oversight_bench.education.prm800k_index ../prm800k --out ../prm800k_index
```

This writes `problems.csv` (one row per problem) and `solutions.csv` (one row per graded solution) and prints a subject × level table. To read one problem's graded solutions the way they're shown above:

```bash
uv run python -m oversight_bench.education.prm800k_index ../prm800k --show test/algebra/1.json
```

## Check yourself

1. You find a phase 2 record with `finish_reason: found_error` and 4 entries in `label.steps`, but 9 in `pre_generated_steps`. Why the difference, and which step is wrong?
2. Problem A's step 2 has `chosen_completion: null`. Does that mean the solution stopped there? How do you tell?
3. Why would a tutor chain built from a phase 2 `solution` record make a poor simulated student?
4. A `unique_id` reads `test/algebra/1234.json`, but the problem is in `math_splits/train.jsonl`. Is that a bug?
