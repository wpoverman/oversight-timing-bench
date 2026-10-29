"""How often the student gets steps and whole problems right at harder MATH levels"""

from __future__ import annotations

import argparse
import json
import random

from .judge import answer_correct, judge
from .prm800k_chains import DATA
from .student import TUTOR, chosen_persona, solve_alone, student_step

LEVELS = (3, 4, 5)
SUBJECTS = ("Algebra", "Prealgebra")
MAX_STEPS = 20
PER_LEVEL = 10
TRIALS = 2

# early, middle and late steps
POSITIONS = (0, 1 / 3, 2 / 3)


def candidates(level: int, graded: bool = True) -> list[dict]:
    # graded mistakes like the level 1 set and no wrong steps cut out
    pool = []
    for split in ("train", "test"):
        data = json.loads((DATA / f"prm800k_chains_{split}.json").read_text(encoding="utf-8"))
        pool += [
            problem
            for problem in data["problems"]
            if problem["level"] == level
            and problem["subject"] in SUBJECTS
            and len(problem["steps"]) <= MAX_STEPS
            and (not graded or any(step["wrong"] for step in problem["steps"]))
            and not problem["dropped_steps"]
        ]
    return sorted(pool, key=lambda problem: problem["id"])


def sample(level: int, count: int = PER_LEVEL, seed: int = 0) -> list[dict]:
    pool = candidates(level)
    return random.Random(seed).sample(pool, min(count, len(pool)))


def step_check(persona, problem: dict, trial: int) -> list[bool]:
    # tutor does the steps before each position then the student tries the next one
    results = []
    steps = problem["steps"]
    for index in sorted({int(len(steps) * share) for share in POSITIONS}):
        work = [(TUTOR, step["text"]) for step in steps[:index]]
        remaining = [step["text"] for step in steps[index:]]
        attempt = student_step(persona, problem, work, trial=trial)
        results.append(judge(problem, work, remaining, attempt, trial).correct)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", default=",".join(map(str, LEVELS)))
    levels = [int(level) for level in parser.parse_known_args()[0].levels.split(",")]
    persona = chosen_persona()
    print(f"student {persona.name}  subjects {', '.join(SUBJECTS)}  up to {MAX_STEPS} steps")
    for level in levels:
        problems = sample(level)
        steps_right = steps_tried = solved = 0
        print(f"\nlevel {level}  {len(candidates(level))} candidates  {len(problems)} sampled")
        for problem in problems:
            row = []
            for trial in range(TRIALS):
                results = step_check(persona, problem, trial)
                steps_right += sum(results)
                steps_tried += len(results)
                done = answer_correct(problem, solve_alone(persona, problem, trial=trial), trial)
                solved += done
                row.append("".join("+" if ok else "." for ok in results) + ("  solved" * done))
            print(f"  {problem['id']:<34} {len(problem['steps']):>2} steps  " + "   ".join(row))
        print(
            f"  steps right {steps_right} of {steps_tried} ({steps_right / steps_tried:.0%})"
            f"  solved alone {solved} of {len(problems) * TRIALS}"
        )


if __name__ == "__main__":
    main()
