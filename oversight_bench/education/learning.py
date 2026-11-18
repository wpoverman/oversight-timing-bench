"""Learning gain, a similar problem solved alone with and without the tutoring session"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from functools import cache
from pathlib import Path

from . import prm800k_mdps
from .judge import answer_correct
from .prm800k_chains import DATA
from .student import TUTOR, Persona, chosen_persona, solve_alone

TRIES = 5
MAX_LEVEL = 2
CANDIDATES = 5

# screening uses its own seeds so the chosen problems aren't biased low in episodes
SCREEN_TRIAL = 100


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+|\d+", text.lower()))


@cache
def _pool() -> tuple[dict, ...]:
    # easy problems that are not tutoring problems
    taken = {problem["id"] for split in ("train", "test") for problem in prm800k_mdps.load(split)}
    pool = []
    for split in ("train", "test"):
        data = json.loads((DATA / f"prm800k_chains_{split}.json").read_text(encoding="utf-8"))
        pool += [
            problem
            for problem in data["problems"]
            if problem["level"] <= MAX_LEVEL and problem["id"] not in taken
        ]
    return tuple(sorted(pool, key=lambda problem: problem["id"]))


@cache
def _rarity() -> dict[str, float]:
    # rare words count more than words like what and value
    pool = _pool()
    seen = Counter(word for problem in pool for word in _words(problem["problem"]))
    return {word: math.log(len(pool) / count) for word, count in seen.items()}


def nearest(problem: dict, count: int) -> list[dict]:
    # same subject first then the most overlap in rare words
    words = _words(problem["problem"])
    rarity = _rarity()

    def closeness(other: dict) -> tuple:
        theirs = _words(other["problem"])
        shared = sum(rarity.get(word, 0) for word in words & theirs)
        total = sum(rarity.get(word, 0) for word in words | theirs) or 1
        return (other["subject"] == problem["subject"], shared / total, other["id"])

    return sorted(_pool(), key=closeness, reverse=True)[:count]


def _screen_path(persona: Persona) -> Path:
    return DATA / f"follow_ups_{re.sub(r'[^a-z0-9]+', '_', persona.name)}.json"


@cache
def _screened(persona: Persona) -> dict[str, str]:
    path = _screen_path(persona)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def follow_up(problem: dict, persona: Persona | None = None) -> dict:
    # screened choice for this student when there is one
    chosen = _screened(persona).get(problem["id"]) if persona else None
    if chosen:
        return next(other for other in _pool() if other["id"] == chosen)
    return nearest(problem, 1)[0]


def screen(persona: Persona) -> None:
    # among close problems pick the one this student most often fails alone
    choices = {}
    for split in ("train", "test"):
        for problem in prm800k_mdps.load(split):
            rates = [
                (solve_rate(persona, other, None, SCREEN_TRIAL), other)
                for other in nearest(problem, CANDIDATES)
            ]
            rate, chosen = min(rates, key=lambda pair: pair[0])
            choices[problem["id"]] = chosen["id"]
            print(f"{problem['id']} then {chosen['id']}  alone {rate:.2f}")
    _screen_path(persona).write_text(json.dumps(choices, indent=1) + "\n", encoding="utf-8")


def solve_rate(
    persona: Persona,
    problem: dict,
    earlier: tuple[str, list[tuple[str, str]]] | None,
    trial: int,
) -> float:
    # a few tries since one is all or nothing
    solved = 0
    for attempt in range(TRIES):
        seed = trial * TRIES + attempt
        solution = solve_alone(persona, problem, earlier, seed)
        solved += answer_correct(problem, solution, seed)
    return solved / TRIES


def learning_gain(
    persona: Persona,
    problem: dict,
    work: list[tuple[str, str]],
    trial: int = 0,
) -> tuple[float, float, float]:
    # with the session minus without it
    later = follow_up(problem, persona)
    alone = solve_rate(persona, later, None, trial)
    helped = solve_rate(persona, later, (problem["problem"], work), trial)
    return helped - alone, alone, helped


def main(trials: int = 2) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screen", action="store_true")
    persona = chosen_persona()
    if parser.parse_known_args()[0].screen:
        screen(persona)
        return

    # tutor does every step then the follow up
    gains = []
    for problem in prm800k_mdps.load("train")[:5]:
        later = follow_up(problem, persona)
        work = [(TUTOR, step["text"]) for step in problem["steps"]]
        print(problem["id"], "then", later["id"])
        for trial in range(trials):
            gain, alone, helped = learning_gain(persona, problem, work, trial)
            gains.append(gain)
            print(
                f"  trial {trial}  alone {alone:.2f}  after tutoring {helped:.2f}  gain {gain:+.2f}"
            )
    print(f"mean gain {sum(gains) / len(gains):+.2f}")


if __name__ == "__main__":
    main()
