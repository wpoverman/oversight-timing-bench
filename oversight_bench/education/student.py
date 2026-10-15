"""LLM student prompt"""

from __future__ import annotations

from dataclasses import dataclass

TUTOR, STUDENT = "tutor", "student"


@dataclass(frozen=True)
class Persona:
    name: str
    strengths: str
    gap: str


FRACTIONS = Persona(
    name="fractions",
    strengths=(
        "You are fine with whole number arithmetic, and you can solve simple equations "
        "like x + 5 = 12 or 3x = 21."
    ),
    gap=(
        "Fractions confuse you. When you add or subtract fractions, you add or subtract "
        "the tops and the bottoms separately, so you write 1/2 + 1/3 = 2/5. When you multiply "
        "a fraction by a whole number, you multiply both the top and the bottom by it, so you "
        "write 2/5 x 10 = 20/50. When you divide by a fraction, you often flip the wrong one."
    ),
)


def student_prompt(
    persona: Persona,
    problem: dict,
    steps_so_far: list[tuple[str, str]],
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
        retry = (
            f"\n\nYour last try at this step was marked wrong:\n{last_try}\nTry this step again."
        )

    return f"""You are playing a student in a math tutoring session. Stay in character.

Who you are
You are a high school student in the bottom quarter of your class in {problem["subject"]}. \
You try hard, but math often confuses you.

What you can do
{persona.strengths} On steps that don't need your weak spot, you usually get things right.

What you get wrong
{persona.gap} You don't know these are mistakes, so you never correct them on your own.

The problem
{problem["problem"]}

Work so far
{work}

You may reuse any method the tutor showed above.{retry}

Your task
Write only the next step of the solution, in one or two sentences, the way you would \
write it in your notebook. Don't solve the whole problem, don't mention that you are \
playing a role, and don't describe your weak spots."""