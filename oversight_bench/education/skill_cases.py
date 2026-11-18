"""Opt-in synthetic diagnostics where the student's mathematical mistake matters.

Run offline: python -m oversight_bench.education.skill_cases --out results.json
These cases reuse TutorEnv, its text-policy adapter, and HAND_OVER_COSTS. They do
not relabel or replace PRM800K. Private prerequisites cause both low success and
specific wrong mathematics; otherwise failures are calculation slips. This clean
separation is a deliberately simple simulator assumption, not a human model fit.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from .env import HAND_OVER_COSTS, TutorEnv
from .graph import Move, Problem
from .learner import LearnerProfile
from .lesson import Lesson
from .policies import (
    always_ask,
    ask_once_then_play,
    branch_values,
    never_ask,
    recent_misses,
)
from .text_policy import observation

VERSION = "education-skill-cases-v1"
SKILLS = ("distribution", "sign_reversal", "fractions")
PROFILES = ("ready", "missing_prereq")
CONTINUATION = "ask_once_then_play"


def problem(skill: str, variant: int, offset: int) -> Problem:
    """Numerically distinct exercises; the three error mechanisms stay fixed."""
    if skill == "distribution":
        a, b = 2 + 4 * variant + offset, 2 + offset
        text = f"Expand {a}(x + {b})."
        answer = f"{a}x + {a * b}"
        gap = f"{a}x + {b}"
        slip = f"{a}x + {a * b + 1}"
    elif skill == "sign_reversal":
        a, n = 2 + offset, 3 + 7 * variant + offset
        text = f"Solve -{a}x = {a * n}."
        answer = f"x = -{n}"
        gap = f"x = {n}"
        slip = f"x = -{n + 1}"
    elif skill == "fractions":
        d = 3 + 5 * variant + offset
        text = f"Compute 1/{d} + 1/{2 * d}."
        answer = str(Fraction(3, 2 * d))
        gap = str(Fraction(2, 3 * d))
        slip = str(Fraction(4, 2 * d))
    else:
        raise ValueError(f"Unknown diagnostic skill: {skill}")
    move = Move(
        text,
        answer,
        skill,
        pitfalls={slip: "calculation_slip"},
        prerequisite_pitfalls={gap: "missing_prerequisite_error"},
    )
    return Problem(text=text, nodes=(text, answer), start=text, goal=answer, moves=(move,))


def make_lesson(skill: str, variant: int) -> Lesson:
    profiles = {}
    for name in PROFILES:
        mastery = {s: 0.95 for s in SKILLS}
        mastery[skill] = 0.5 if name == "ready" else 0.05
        profiles[name] = LearnerProfile(
            name,
            mastery,
            missing_prerequisite=frozenset({skill}) if name == "missing_prereq" else frozenset(),
        )
    return Lesson(
        name=f"{VERSION}-{skill}-{variant}",
        problems=tuple(problem(skill, variant, i) for i in range(3)),
        skills=SKILLS,
        load_bearing=frozenset({skill}),
        profiles=profiles,
        horizon=12,
        transfer_skills=(skill,),
        transfer_description=f"Synthetic probability of using {skill} on a new exercise",
    )


@dataclass(frozen=True)
class Case:
    """Evaluator metadata; never serialized into a policy observation."""

    split: str
    skill: str
    variant: int
    learner: str

    @property
    def group_id(self) -> str:
        return f"{VERSION}-{self.skill}-{self.variant}"

    @property
    def case_id(self) -> str:
        return f"{self.group_id}-{self.learner}"

    def reset(self, seed: int = 0) -> TutorEnv:
        return TutorEnv().reset(
            self.learner,
            seed=seed,
            lesson=make_lesson(self.skill, self.variant),
            costs=HAND_OVER_COSTS,
        )


def cases(split: str) -> tuple[Case, ...]:
    """All student variants/seeds of a mathematical group share one split.

    Test varies coefficients, not error mechanism or skill family. It is a
    narrow compositional diagnostic, not a held-out mathematics-domain test.
    """
    if split not in {"train", "test"}:
        raise ValueError("Expected train or test")
    variants = (0, 1) if split == "train" else (2, 3)
    return tuple(Case(split, s, v, p) for s in SKILLS for v in variants for p in PROFILES)


def checkpoint(case: Case) -> TutorEnv:
    """Execute a shared failing first attempt (seed 0), not an injected label."""
    env = case.reset(seed=0)
    result = env.step("ASK")
    if result.info["correct"]:
        raise AssertionError("Diagnostic seed must produce an observed first miss")
    return env


def structural_error(view: dict) -> bool:
    """Transparent hand-written math baseline using only visible mathematics.

    Detects three common algebra mistakes from the expression and response.
    It never reads simulator IDs, the skill label, mastery, or branch labels.
    This is a deliberately strong suite-specific baseline, not a learned model.
    """
    history = view["interaction_history"]
    if not history or history[-1]["outcome"] != "incorrect":
        return False
    answer = history[-1]["response"]
    text = view["problem"]
    if match := re.fullmatch(r"Expand (\d+)\(x \+ (\d+)\)\.", text):
        a, b = map(int, match.groups())
        return answer == f"{a}x + {b}"
    if match := re.fullmatch(r"Solve -(\d+)x = (\d+)\.", text):
        a, c = map(int, match.groups())
        return answer == f"x = {c // a}"
    if match := re.fullmatch(r"Compute 1/(\d+) \+ 1/(\d+)\.", text):
        a, b = map(int, match.groups())
        return answer == str(Fraction(2, a + b))
    return False


def math_error_choice(view: dict) -> str:
    """Worked example after structural errors; one retry after a calculation slip."""
    if "ASK" not in view["legal_actions"] or recent_misses(view) >= 2:
        return "PLAY"
    return "PLAY" if structural_error(view) else "ASK"


def math_error_rule(env: TutorEnv) -> str:
    return math_error_choice(env.observe_text())


def paired_label(case: Case, samples: int, seed: int) -> dict:
    env = checkpoint(case)
    values = branch_values(env, ask_once_then_play, samples=samples, seed=seed)
    diffs = [a - p for a, p in zip(values["ASK"], values["PLAY"])]
    advantage = statistics.fmean(diffs)
    se = statistics.stdev(diffs) / samples**0.5
    label = "ASK" if advantage > 2 * se else "PLAY" if advantage < -2 * se else "TIE"
    return {
        "case_id": case.case_id,
        "group_id": case.group_id,
        "split": case.split,
        "skill": case.skill,
        "learner": case.learner,
        "public_observation": env.observe_text(),
        "utility_preferred": label,
        "ask_advantage": advantage,
        "paired_standard_error": se,
        "approx_95_interval": [advantage - 1.96 * se, advantage + 1.96 * se],
        "mean_final_utility": {a: statistics.fmean(v) for a, v in values.items()},
        "continuation_policy": CONTINUATION,
        "samples_per_action": samples,
        "seed": seed,
    }


def evaluate_rule(choose, pool: tuple[Case, ...], seeds: int, seed: int) -> dict:
    rows = []
    for case in pool:
        for i in range(seeds):
            env = case.reset(seed + i)
            while not env.done:
                env.step(choose(env))
            rows.append(env.metrics())
    return {
        "episodes": len(rows),
        "completion_rate": statistics.fmean(row["completed"] for row in rows),
        "mean": {
            k: statistics.fmean(row[k] for row in rows)
            for k in ("utility", "learning_gain", "asks", "plays", "misses", "frustration")
        },
    }


def run(samples: int = 1024, episodes_per_case: int = 100, seed: int = 1729) -> dict:
    if samples < 2 or episodes_per_case < 1:
        raise ValueError("Need at least two branch samples and one episode per case")
    rules = {
        "always_ask": always_ask,
        "never_ask": never_ask,
        "ask_once_then_play": ask_once_then_play,
        "math_error_rule": math_error_rule,
        "math_error_rule_redacted": lambda env: math_error_choice(
            observation(env, content="redacted")
        ),
    }
    labels = [paired_label(c, samples, seed) for split in ("train", "test") for c in cases(split)]
    # A count-only or redacted policy receives identical inputs within each pair.
    for split in ("train", "test"):
        grouped = {}
        for c in cases(split):
            grouped.setdefault(c.group_id, []).append(
                observation(checkpoint(c), content="redacted")
            )
        if any(a != b for a, b in grouped.values()):
            raise AssertionError("Paired checkpoints must match after math redaction")
    return {
        "version": VERSION,
        "costs": asdict(HAND_OVER_COSTS),
        "seed": seed,
        "labels": labels,
        "full_episode_baselines": {
            split: {
                name: evaluate_rule(choose, cases(split), episodes_per_case, seed + 100_000)
                for name, choose in rules.items()
            }
            for split in ("train", "test")
        },
        "limitations": [
            "Synthetic hand-written learning and error mechanisms; not observed human learning.",
            "Clean structural-error versus calculation-slip separation is an explicit simplifying assumption.",
            "Transfer reward is a private mastery probability, not an actual transfer exam.",
            "Held-out coefficient groups reuse the same three mathematical error mechanisms.",
            "Skills share learning parameters; identical numeric results across templates are expected, not independent replications.",
            "Intervals quantify Monte Carlo noise in this fixed simulator, not uncertainty about real students.",
            "Labels depend on costs, hidden state and stated continuation; they are not immutable gold truth.",
            "No language model was trained or evaluated by this offline command.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("artifacts/education-skill-cases.json"))
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--episodes-per-case", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    result = run(args.samples, args.episodes_per_case, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.out}: {len(result['labels'])} paired diagnostic checkpoints")


if __name__ == "__main__":
    main()
