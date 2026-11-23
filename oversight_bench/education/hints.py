"""Hints after a missed step written by a fixed model that never give the step away"""

from __future__ import annotations

import argparse
import re

from .judge import chosen_model
from .llm import ask
from .student import STUDENT

MAX_TOKENS = 120
MAX_WORDS = 30

# one rewrite of a hint that gave the result away before the plain hint
TRIES = 2

SYSTEM = (
    "You write one short hint for a math student who got a step wrong. A hint helps the "
    "student find the step on their own and never gives the step's result."
)

# the ladder after each miss with showing the step as the last rung
LEVELS = {
    1: (
        "This is the student's first miss on this step. Point to what is wrong in their try, "
        "such as which calculation or which part, without saying how to fix it."
    ),
    2: (
        "This is the student's second miss on this step. Name the rule or method the step "
        "needs and what to use it on, without doing the calculation."
    ),
}

# used when every try gave the result away
PLAIN = {
    1: "Look again at your last try, part of it is wrong.",
    2: "Think about which rule or method this step needs.",
}

NUMBER = re.compile(r"\d+(?:\.\d+)?")


def chosen_hint_model() -> str | None:
    # off unless asked, written by the judge's model unless another is named
    parser = argparse.ArgumentParser()
    parser.add_argument("--hints", action="store_true")
    parser.add_argument("--hint-model")
    args = parser.parse_known_args()[0]
    if not args.hints:
        return None
    return args.hint_model or chosen_model()


def level(misses: int) -> int:
    return min(misses, max(LEVELS))


def new_numbers(reference: str, *seen: str) -> set[str]:
    # numbers the reference step brings that the student has not seen
    known = {number for text in seen for number in NUMBER.findall(text)}
    return set(NUMBER.findall(reference)) - known


def leaked(hint: str, reference: str, *seen: str) -> set[str]:
    return new_numbers(reference, *seen) & set(NUMBER.findall(hint))


def clean(reply: str) -> str:
    # first line only, cut to the word limit
    line = next((line for line in reply.splitlines() if line.strip()), "")
    words = line.strip().strip('"').split()
    return " ".join(words[:MAX_WORDS])


def hint_messages(
    problem: dict,
    work: list[tuple[str, str]],
    reference: str,
    last_try: str,
    misses: int,
) -> list[dict]:
    done = "\n".join(
        f"{number}. ({'student' if who == STUDENT else 'tutor'}) {text}"
        for number, (who, text) in enumerate(work, start=1)
    )
    prompt = f"""The problem
{problem["problem"]}

Work so far
{done or "(nothing yet)"}

The correct next step
{reference}

The student's wrong try at this step
{last_try}

{LEVELS[level(misses)]} Write one plain text sentence of at most 25 words, with math \
like 2/5 and 3 x 4 and no LaTeX. Never write the result of the correct next step, or any \
number from it that is not already in the problem, the work so far or the student's try. \
Reply with only the hint."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def write_hint(
    model: str,
    problem: dict,
    work: list[tuple[str, str]],
    reference: str,
    last_try: str,
    misses: int,
    trial: int = 0,
) -> tuple[str, bool]:
    # the hint and whether the plain one stood in for a hint that gave the step away
    seen = (problem["problem"], last_try, *(text for _, text in work))
    messages = hint_messages(problem, work, reference, last_try, misses)
    for _ in range(TRIES):
        hint = clean(ask(messages, model, 0, trial, MAX_TOKENS))
        given = leaked(hint, reference, *seen)
        if hint and not given:
            return hint, False
        # the rewrite sees the first reply so a replay asks the same thing
        fault = f"gives away {', '.join(sorted(given))}" if given else "is empty"
        messages = [
            *messages,
            {"role": "assistant", "content": hint},
            {"role": "user", "content": f"That hint {fault}. Write a new hint."},
        ]
    return PLAIN[level(misses)], True
