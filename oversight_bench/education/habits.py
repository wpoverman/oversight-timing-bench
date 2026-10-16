"""Buggy fraction rules applied to a student's written step"""

from __future__ import annotations

import random
import re
from collections.abc import Callable

ADD_SUB, TIMES_WHOLE, SIMPLIFY, DIVIDE = "add_sub", "times_whole", "simplify", "divide"
FRACTION_HABITS = (ADD_SUB, TIMES_WHOLE, SIMPLIFY, DIVIDE)

START_STRENGTH = 0.9
WATCH_FACTOR = 0.8

Fraction = tuple[int, int]


# the rules


def add_sub(a: int, b: int, c: int, d: int, sign: str) -> Fraction | None:
    if sign == "+":
        return a + c, b + d
    # no zero or negative bottoms
    if b - d <= 0:
        return None
    return a - c, b - d


def times_whole(n: int, a: int, b: int) -> Fraction:
    return n * a, n * b


def simplify(a: int, b: int) -> Fraction | None:
    top, bottom = str(a), str(b)
    for digit in top:
        if digit in bottom:
            top, bottom = top.replace(digit, "", 1), bottom.replace(digit, "", 1)
            if top and bottom and int(bottom):
                return int(top), int(bottom)
            return None
    return None


def divide(a: int, b: int, c: int, d: int) -> Fraction:
    return b * c, a * d


def show(fraction: Fraction) -> str:
    top, bottom = fraction
    return str(top) if bottom == 1 else f"{top}/{bottom}"


# patterns in plain text math

F = r"(?<![\d/.])(\d+)\s*/\s*(\d+)(?![\d/.])"
W = r"(?<![\d/.])(\d+)(?![\d/.])"
TIMES = r"\s*(?:x|\*|×|times)\s*"
OVER = r"\s*(?:÷|divided by)\s*"
EQUALS = r"\s*(?:=|is|equals)\s*"

PATTERNS: tuple[tuple[str, re.Pattern, Callable[..., Fraction | None]], ...] = (
    (
        ADD_SUB,
        re.compile(F + r"\s*([+\-−])\s*" + F + EQUALS),
        lambda a, b, s, c, d: add_sub(int(a), int(b), int(c), int(d), "+" if s == "+" else "-"),
    ),
    (
        TIMES_WHOLE,
        re.compile(W + TIMES + F + EQUALS),
        lambda n, a, b: times_whole(int(n), int(a), int(b)),
    ),
    (
        TIMES_WHOLE,
        re.compile(F + TIMES + W + EQUALS),
        lambda a, b, n: times_whole(int(n), int(a), int(b)),
    ),
    (
        DIVIDE,
        re.compile(F + OVER + F + EQUALS),
        lambda a, b, c, d: divide(int(a), int(b), int(c), int(d)),
    ),
    (
        DIVIDE,
        re.compile(W + OVER + F + EQUALS),
        lambda n, c, d: divide(int(n), 1, int(c), int(d)),
    ),
    (
        SIMPLIFY,
        re.compile(F + EQUALS),
        lambda a, b: simplify(int(a), int(b)),
    ),
    (
        SIMPLIFY,
        re.compile(W + OVER + W + EQUALS),
        lambda a, b: simplify(int(a), int(b)),
    ),
)


def _calculations(step: str, habits: tuple[str, ...]) -> list[tuple[str, re.Match, Fraction]]:
    # every covered calculation in order with its buggy result
    found = []
    for rule, pattern, buggy in PATTERNS:
        if rule in habits:
            for match in pattern.finditer(step):
                result = buggy(*match.groups())
                if result is not None:
                    found.append((match.start(), rule, match, result))
    return [(rule, match, result) for _, rule, match, result in sorted(found, key=lambda f: f[0])]


def apply_habits(
    step: str,
    habits: tuple[str, ...] = FRACTION_HABITS,
    strengths: dict[str, float] | None = None,
    rng: random.Random | None = None,
) -> tuple[str, str | None]:
    calculations = _calculations(step, habits)
    if not calculations:
        return step, None
    rule, match, result = calculations[0]

    # a weakened habit sometimes lets the student get it right
    if strengths is not None and (rng or random).random() >= strengths.get(rule, 1.0):
        return step, None

    # buggy result replaces the rest of the step
    return f"{step[: match.end()]}{show(result)}.", rule


# learning from the tutor


def start_strengths(habits: tuple[str, ...] = FRACTION_HABITS) -> dict[str, float]:
    return dict.fromkeys(habits, START_STRENGTH)


def plain(text: str) -> str:
    # latex math to the plain text the patterns read
    text = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text)
    text = re.sub(r"\\[dt]?frac(\d)(\d)", r"\1/\2", text)
    text = re.sub(r"\\(?:times|cdot)", " x ", text)
    text = text.replace("\\div", " ÷ ")
    text = re.sub(r"\\(?:left|right)", "", text)
    return text.replace("$", "")


def demonstrated(step: str, habits: tuple[str, ...] = FRACTION_HABITS) -> set[str]:
    return {rule for rule, _, _ in _calculations(plain(step), habits)}


def weaken(strengths: dict[str, float], rules: set[str], factor: float = WATCH_FACTOR) -> None:
    for rule in rules:
        if rule in strengths:
            strengths[rule] *= factor
