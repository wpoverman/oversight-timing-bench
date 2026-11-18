"""Judge for a student step against the PRM800K reference, and for a final answer"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from functools import cache

from . import prm800k_mdps
from .llm import ask
from .student import CHECKS, STUDENT, TUTOR, chosen_persona, student_step

MODEL = "gpt-4.1-mini-2025-04-14"
MAX_TOKENS = 400

ANSWER_SYSTEM = "You check a student's final answer against the correct one."

SYSTEM = (
    "You grade one step of a student's math work. You give credit only for what the student "
    "wrote, never for work you do yourself while checking."
)


@cache
def chosen_model() -> str:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", default=MODEL)
    return parser.parse_known_args()[0].judge


# backslashes from math notation that are not JSON escapes, skipping ones already escaped
LATEX = re.compile(r'\\\\|\\(?![\\"/bfnrt]|u[0-9a-fA-F]{4})')


@dataclass(frozen=True)
class Verdict:
    correct: bool
    covered: int


def label(index: int) -> str:
    # letters so example steps never look like the numbered work
    return chr(ord("A") + index) if index < 26 else f"Z{index - 25}"


def judge_messages(
    problem: dict,
    steps_so_far: list[tuple[str, str]],
    remaining: list[str],
    step: str,
) -> list[dict]:
    work = "\n".join(
        f"{number}. ({who}) {text}" for number, (who, text) in enumerate(steps_so_far, start=1)
    )
    example = "\n".join(f"{label(index)}. {text}" for index, text in enumerate(remaining))
    prompt = f"""The problem
{problem["problem"]}

Work so far
{work or "(nothing yet)"}

The rest of one correct solution, step by step (other correct approaches are fine)
{example}

The student's next step
{step}

Grade the student's step and answer with only a JSON object with these keys in this order.
"check": redo each calculation the student wrote, in a few words
"wrote": the last result the student actually wrote, copied from their step, or "" if \
they only restated, planned or described what to do
"correct": false if any calculation or claim in the student's step is wrong
"new": true if the step does real work toward the answer, even by another correct \
approach, false if it only restates the problem or earlier work or only says what to do
"done": the letters of the example steps whose result the student's own text shows, \
like ["A", "B"]. Never count steps you worked out yourself, steps only in the work so far \
or steps the student only planned. A correct final answer the student wrote counts \
as every step."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def _escape(match: re.Match) -> str:
    # an escaped pair stays as it is and a lone backslash is doubled
    return match.group(0) if len(match.group(0)) == 2 else "\\\\"


def read_verdict(reply: str, steps_left: int) -> Verdict:
    # a reply that is not the expected JSON counts as wrong
    found = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        fields = json.loads(LATEX.sub(_escape, found.group(0))) if found else {}
        # Do not interpret a string such as "AB" as two completed steps, or
        # arbitrary truthy JSON values as the student's written result.
        if (
            not isinstance(fields, dict)
            or type(fields.get("correct")) is not bool
            or type(fields.get("new", False)) is not bool
            or not isinstance(fields.get("wrote", ""), str)
            or not isinstance(fields.get("done", []), list)
        ):
            return Verdict(False, 0)
        labels = {label(index): index + 1 for index in range(steps_left)}
        done = {labels.get(str(item).strip().upper(), 0) for item in fields.get("done") or []}
    except (ValueError, TypeError, AttributeError):
        return Verdict(False, 0)

    # a run from the next step that may skip one trivial step at a time
    covered = 0
    if not fields.get("wrote"):
        done = set()
    for step in sorted(done - {0}):
        if step > covered + 2:
            break
        covered = step
    if fields.get("correct") is not True or not (fields.get("new") is True or covered):
        return Verdict(False, 0)
    return Verdict(True, covered)


def judge(
    problem: dict,
    steps_so_far: list[tuple[str, str]],
    remaining: list[str],
    step: str,
    trial: int = 0,
) -> Verdict:
    # correct with how many example steps the student's own writing covers
    messages = judge_messages(problem, steps_so_far, remaining, step)
    reply = ask(messages, chosen_model(), 0, trial, MAX_TOKENS)
    verdict = read_verdict(reply, len(remaining))

    # reaching the end needs the right final answer
    if verdict.covered == len(remaining) and not answer_correct(problem, step, trial):
        return Verdict(verdict.correct, 0)
    return verdict


def _verdict(reply: str) -> bool:
    # verdict on the last line after the working
    return (reply.splitlines() or [""])[-1].strip(" *.").upper() == "YES"


def answer_messages(problem: dict, solution: str) -> list[dict]:
    prompt = f"""The problem
{problem["problem"]}

The correct final answer
{problem["answer"]}

The student's solution
{solution}

Does the student's final answer equal the correct final answer? Equivalent forms count, \
such as 1/2 and 0.5. Judge only the final answer, not the working. Say in one short line \
what the student's final answer is. Then write YES or NO alone on the last line."""
    return [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": prompt}]


def answer_correct(problem: dict, solution: str, trial: int = 0) -> bool:
    reply = ask(answer_messages(problem, solution), chosen_model(), 0, trial, MAX_TOKENS)
    return _verdict(reply)


def main() -> None:
    persona = chosen_persona()
    problems = {problem["id"]: problem for problem in prm800k_mdps.load("train")}
    accepted = 0
    for problem_id, done, prior in CHECKS:
        problem = problems[problem_id]
        steps = [(TUTOR, step["text"]) for step in problem["steps"][:done]]
        if prior:
            steps.append((STUDENT, prior))
        remaining = [step["text"] for step in problem["steps"][done:]]
        print(f"{problem_id}  after {done} tutor steps")
        print(f"  reference  {remaining[0]}")
        for trial in range(5):
            step = student_step(persona, problem, steps, trial=trial)
            verdict = judge(problem, steps, remaining, step, trial)
            accepted += verdict.correct
            mark = f"YES {verdict.covered}" if verdict.correct else "NO   "
            print(f"  {mark}  {step}")
        print()
    print(f"steps judged correct  {accepted} of {len(CHECKS) * 5}")


if __name__ == "__main__":
    main()
