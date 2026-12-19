"""Student played by a small local model, with mistakes of its own"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass

from . import prm800k_mdps
from .llm import LOCAL, ask

TUTOR, STUDENT = "tutor", "student"

# numbered work lines the model sometimes writes itself
WORK_LABEL = r"\s*\d+\.\s*\((?:you|tutor)\)\s*"
TEMPERATURE = 0.8
MAX_TOKENS = 80
SOLUTION_TOKENS = 500


@dataclass(frozen=True)
class Example:
    problem: str
    steps: tuple[tuple[str, str], ...]
    reply: str


@dataclass(frozen=True)
class Persona:
    name: str
    who: str
    strengths: str
    examples: tuple[Example, ...]
    model: str
    backend: str = LOCAL
    temperature: float = TEMPERATURE


# examples teach the format
FORMAT_EXAMPLES = (
    Example(
        "What is 2/3 + 1/4?",
        (),
        "I find a common bottom, so 2/3 + 1/4 = 8/12 + 3/12 = 11/12.",
    ),
    Example("Solve 2x + 3 = 11 for x.", (), "I subtract 3 from both sides, so 2x = 8."),
    Example(
        "A recipe uses 3/8 of a 40 ounce bag of flour. How many ounces is that?",
        ((TUTOR, "We need to work out 40 x 3/8."),),
        "40 x 3/8 = 120/8 = 15.",
    ),
)

# small local models from weakest to strongest
LOCAL_MODELS = (
    "tinyllama",
    "qwen2.5:0.5b",
    "llama3.2:1b",
    "qwen2.5:1.5b",
    "qwen2.5:3b",
    "qwen2.5:7b",
)


def local_student(model: str) -> Persona:
    return Persona(
        name=model,
        who="You are a middle school student who finds math hard.",
        strengths="You know basic arithmetic and try your best on each step.",
        examples=FORMAT_EXAMPLES,
        model=model,
    )


PERSONAS = {model: local_student(model) for model in LOCAL_MODELS}
DEFAULT = PERSONAS["qwen2.5:1.5b"]


def _work(steps_so_far: list[tuple[str, str]] | tuple[tuple[str, str], ...]) -> str:
    # work so far with who did each step
    if not steps_so_far:
        return "(nothing yet)"
    return "\n".join(
        f"{number}. ({'you' if who == STUDENT else 'tutor'}) {text}"
        for number, (who, text) in enumerate(steps_so_far, start=1)
    )


def _turn(
    problem: str,
    steps_so_far: list[tuple[str, str]] | tuple[tuple[str, str], ...],
    last_try: str | None = None,
    hint: str | None = None,
) -> str:
    # retry after a step marked wrong with the tutor's hint when there is one
    retry = ""
    if last_try is not None:
        retry = f"\n\nYour last try at this step was marked wrong\n{last_try}"
        if hint:
            retry += f"\nA hint from your tutor\n{hint}"
        retry += "\nTry this step again."

    return f"""The problem
{problem}

Work so far
{_work(steps_so_far)}{retry}

Write only your next step, one sentence, then stop."""


def _system(persona: Persona, problem: dict, task: str) -> str:
    return f"""You are playing a student in a math tutoring session. Stay in character.

Who you are
{persona.who} This problem is from {problem["subject"]}.

What you can do
{persona.strengths}

How to answer
{task} Write math as plain text like 2/5 and 3 x 4, not LaTeX. Don't mention that you \
are playing a role."""


STEP_TASK = (
    "Write exactly one step: the single next step after the work so far, in one sentence. "
    'Do one calculation and write it as "calculation = result". Then stop. Do not do any '
    "later steps, even if you know them. Only give the final answer if this step finishes "
    "the problem. You may reuse any method the tutor showed."
)

SOLUTION_TASK = (
    "Solve the whole problem on your own, one short step per line. End with a last line "
    'that says "Answer: " and your final answer.'
)


def student_messages(
    persona: Persona,
    problem: dict,
    steps_so_far: list[tuple[str, str]],
    last_try: str | None = None,
    hint: str | None = None,
) -> list[dict]:
    # earlier answers that show the format
    messages = [{"role": "system", "content": _system(persona, problem, STEP_TASK)}]
    for example in persona.examples:
        messages.append({"role": "user", "content": _turn(example.problem, example.steps)})
        messages.append({"role": "assistant", "content": example.reply})
    work = _turn(problem["problem"], steps_so_far, last_try, hint)
    messages.append({"role": "user", "content": work})
    return messages


def student_step(
    persona: Persona,
    problem: dict,
    steps_so_far: list[tuple[str, str]],
    last_try: str | None = None,
    trial: int = 0,
    hint: str | None = None,
) -> str:
    # first paragraph of the reply is the step
    messages = student_messages(persona, problem, steps_so_far, last_try, hint)
    reply = ask(messages, persona.model, persona.temperature, trial, MAX_TOKENS, persona.backend)
    step = reply.split("\n\n")[0]

    # stop where the model starts writing more numbered work lines
    step = re.sub(f"^{WORK_LABEL}", "", step)
    return re.split(WORK_LABEL, step)[0].strip()


def solution_messages(
    persona: Persona,
    problem: dict,
    earlier: tuple[str, list[tuple[str, str]]] | None = None,
) -> list[dict]:
    # an earlier tutoring session when there is one
    session = ""
    if earlier is not None:
        earlier_problem, earlier_work = earlier
        session = f"""Earlier today your tutor worked through this problem with you
{earlier_problem}

{_work(earlier_work)}

"""
    prompt = f"""{session}Now solve this problem on your own
{problem["problem"]}"""
    return [
        {"role": "system", "content": _system(persona, problem, SOLUTION_TASK)},
        {"role": "user", "content": prompt},
    ]


def solve_alone(
    persona: Persona,
    problem: dict,
    earlier: tuple[str, list[tuple[str, str]]] | None = None,
    trial: int = 0,
) -> str:
    messages = solution_messages(persona, problem, earlier)
    return ask(
        messages, persona.model, persona.temperature, trial, SOLUTION_TOKENS, persona.backend
    )


# hard and easy steps with any student work already done
CHECKS = (
    ("train/algebra/2231.json", 0, None),
    ("train/prealgebra/245.json", 1, None),
    ("train/algebra/1385.json", 0, None),
    ("train/algebra/1385.json", 1, None),
    ("train/algebra/1385.json", 1, "3 x 8 = 24 and 2 x 6 = 12, so it becomes 8 + 24/12."),
    ("train/intermediate_algebra/1875.json", 0, None),
)


def chosen_persona() -> Persona:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", choices=sorted(PERSONAS), default=DEFAULT.name)
    return PERSONAS[parser.parse_known_args()[0].student]


def main() -> None:
    persona = chosen_persona()
    problems = {problem["id"]: problem for problem in prm800k_mdps.load("train")}
    for problem_id, done, prior in CHECKS:
        problem = problems[problem_id]
        steps = [(TUTOR, step["text"]) for step in problem["steps"][:done]]
        if prior:
            steps.append((STUDENT, prior))
        print(f"{problem_id}  after {done} tutor steps")
        if prior:
            print(f"  student did  {prior}")
        print(f"  reference  {problem['steps'][done]['text']}")
        for trial in range(5):
            print(f"  trial {trial}    {student_step(persona, problem, steps, trial=trial)}")
        print()


if __name__ == "__main__":
    main()
