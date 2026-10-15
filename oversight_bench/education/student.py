"""LLM student with buggy fraction habits

uv run --extra llm python -m oversight_bench.education.student
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from . import prm800k_mdps
from .habits import FRACTION_HABITS, apply_habits

TUTOR, STUDENT = "tutor", "student"
MODEL = "gpt-4.1-nano-2025-04-14"
TEMPERATURE = 0.3
MAX_TOKENS = 150


@dataclass(frozen=True)
class Example:
    problem: str
    steps: tuple[tuple[str, str], ...]
    reply: str


@dataclass(frozen=True)
class Persona:
    name: str
    strengths: str
    habits: tuple[str, ...]
    examples: tuple[Example, ...]


# examples teach the format and the habits module adds the mistakes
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

FRACTIONS = Persona(
    name="fractions",
    strengths=(
        "You are fine with whole number arithmetic, and you can solve simple equations "
        "like x + 5 = 12 or 3x = 21. Fractions confuse you."
    ),
    habits=FRACTION_HABITS,
    examples=FORMAT_EXAMPLES,
)


def _turn(
    problem: str,
    steps_so_far: list[tuple[str, str]] | tuple[tuple[str, str], ...],
    last_try: str | None = None,
) -> str:
    # work so far with who did each step
    if steps_so_far:
        work = "\n".join(
            f"{number}. ({'you' if who == STUDENT else 'tutor'}) {text}"
            for number, (who, text) in enumerate(steps_so_far, start=1)
        )
    else:
        work = "(nothing yet)"

    # retry after a step marked wrong
    retry = ""
    if last_try is not None:
        retry = f"\n\nYour last try at this step was marked wrong\n{last_try}\nTry this step again."

    return f"""The problem
{problem}

Work so far
{work}{retry}

Write your next step."""


def student_messages(
    persona: Persona,
    problem: dict,
    steps_so_far: list[tuple[str, str]],
    last_try: str | None = None,
) -> list[dict]:
    system = f"""You are playing a student in a math tutoring session. Stay in character.

Who you are
You are a high school student in the bottom quarter of your class in {problem["subject"]}. \\
You try hard, but math often confuses you.

What you can do
{persona.strengths}

How to answer
Write only the next step of the solution, in one or two sentences, the way you would \\
write it in your notebook. Work out every calculation in the step and write it as \\
"calculation = result", rather than only setting it up. Write math as plain text like \\
2/5 and 3 x 4, not LaTeX. You may reuse any method the tutor showed. Don't solve the \\
whole problem and don't mention that you are playing a role."""

    # earlier answers that show the format
    messages = [{"role": "system", "content": system}]
    for example in persona.examples:
        messages.append({"role": "user", "content": _turn(example.problem, example.steps)})
        messages.append({"role": "assistant", "content": example.reply})
    messages.append({"role": "user", "content": _turn(problem["problem"], steps_so_far, last_try)})
    return messages


@cache
def _client():
    from openai import OpenAI

    return OpenAI()


def _ask(messages: list[dict], trial: int) -> str:
    response = _client().chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        seed=trial,
    )
    return response.choices[0].message.content.strip()


def student_step(
    persona: Persona,
    problem: dict,
    steps_so_far: list[tuple[str, str]],
    last_try: str | None = None,
    trial: int = 0,
) -> tuple[str, str, str | None]:
    # honest attempt then the persona's habits applied
    attempt = _ask(student_messages(persona, problem, steps_so_far, last_try), trial)
    final, habit = apply_habits(attempt, persona.habits)
    return attempt, final, habit


# fraction steps and controls with any student work already done
CHECKS = (
    ("train/algebra/2231.json", 0, None),
    ("train/prealgebra/245.json", 1, None),
    ("train/algebra/1385.json", 0, None),
    ("train/algebra/1385.json", 1, None),
    ("train/algebra/1385.json", 1, "3 x 8 = 24 and 2 x 6 = 12, so it becomes 8 + 24/12."),
    ("train/intermediate_algebra/1875.json", 0, None),
)


def main() -> None:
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
            attempt, final, habit = student_step(FRACTIONS, problem, steps, trial=trial)
            print(f"  trial {trial}    {final}")
            if habit:
                print(f"     {habit}    {attempt}")
        print()


if __name__ == "__main__":
    main()
