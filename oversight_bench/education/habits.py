"""Buggy fraction rules applied to a student's written step"""

from __future__ import annotations

import re
from collections.abc import Callable

ADD_SUB, TIMES_WHOLE, SIMPLIFY, DIVIDE = "add_sub", "times_whole", "simplify", "divide"
FRACTION_HABITS = (ADD_SUB, TIMES_WHOLE, SIMPLIFY, DIVIDE)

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


def apply_habits(step: str, habits: tuple[str, ...] = FRACTION_HABITS) -> tuple[str, str | None]:
    # earliest calculation an enabled habit covers
    found = []
    for rule, pattern, buggy in PATTERNS:
        if rule in habits:
            for match in pattern.finditer(step):
                found.append((match.start(), rule, match, buggy))
    for _, rule, match, buggy in sorted(found, key=lambda item: item[0]):
        result = buggy(*match.groups())
        if result is not None:
            # buggy result replaces the rest of the step
            return f"{step[: match.end()]}{show(result)}.", rule
    return step, None
