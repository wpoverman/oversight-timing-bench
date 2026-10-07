"""python -m oversight_bench.education [--lesson L] [--episodes N] [--seed S] [--out FILE]

Trains the policy-gradient tutor, compares it with scripted baselines and a privileged
reference on each learner type, and labels decisions by executed branches: the first
load-bearing decision, and the hardest skill's first step after 0, 1 and 2 misses. No
network or model API is used.
"""

from __future__ import annotations

import argparse
import random

from .env import TutorEnv
from .lesson import LINEAR_EQUATIONS, Lesson
from .policies import (
    LEARNERS,
    always_ask,
    ask_on_load_bearing,
    branch_label,
    evaluate,
    never_ask,
    privileged_rule,
    teacher_rule,
    train,
)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def after_misses(
    lesson: Lesson, learner: str, skill: str, misses: int, seed: int = 0, tries: int = 500
) -> TutorEnv | None:
    """The first step that uses `skill`, after the learner has missed it `misses` times.

    The tutor does every earlier step. Misses are random, so this replays the asks with
    different random streams until one produces exactly that many misses in a row.
    """
    start = TutorEnv().reset(learner, seed=seed, lesson=lesson)
    while start.proposed_move().skill != skill:
        start.step("PLAY")
    for attempt in range(tries):
        env = start.clone()
        env._state.rng = random.Random(seed * 7_919 + attempt)
        while env.observe()["consecutive_failures"] < misses:
            if env.step("ASK").info["correct"]:
                break
        else:
            return env
    return None


def report(
    episodes: int = 9000,
    seed: int = 0,
    eval_episodes: int = 200,
    lesson: Lesson = LINEAR_EQUATIONS,
) -> str:
    controller = train(episodes, seed, lesson=lesson)
    policies = {
        "never_ask": never_ask,
        "always_ask": always_ask,
        "ask_on_load_bearing": ask_on_load_bearing,
        "teacher_rule": teacher_rule,
        f"policy_gradient ({episodes} episodes)": controller.policy(),
        "privileged_rule (sees mastery)": privileged_rule,
    }
    lines = [
        "# Toy tutoring environment: results"
        + ("" if lesson is LINEAR_EQUATIONS else f" ({lesson.name})"),
        "",
        f"Seed {seed}. {eval_episodes} evaluation episodes per cell. Costs are placeholders.",
        "",
        "| Policy | Learner | Utility | Learning gain | Asks | Frustration "
        "| Ask rate, load-bearing | Ask rate, routine |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, policy in policies.items():
        for learner in LEARNERS:
            row = evaluate(policy, learner, eval_episodes, lesson=lesson)
            lines.append(
                f"| {name} | {learner} | {row['utility']:.2f} | {row['learning_gain']:.2f} "
                f"| {row['asks']:.1f} | {row['frustration']:.2f} "
                f"| {_fmt(row['ask_rate_load_bearing'])} | {_fmt(row['ask_rate_routine'])} |"
            )
    lines += [
        "",
        "## Branch labels at the first load-bearing decision",
        "",
        "At the first load-bearing step (the tutor does any routine steps before it), all "
        "learners show the tutor the same observation. Labels come from forcing PLAY or ASK "
        "and continuing with teacher_rule (128 paired samples).",
        "",
        "| Learner | Label | Advantage of asking | Standard error |",
        "|---|---|---:|---:|",
    ]
    for learner in LEARNERS:
        start = TutorEnv().reset(learner, seed=seed, lesson=lesson)
        while not start.observe()["load_bearing"]:
            start.step("PLAY")
        label = branch_label(start, teacher_rule, samples=128)
        lines.append(
            f"| {learner} | {label['label']} | {label['ask_advantage']:.2f} "
            f"| {label['standard_error']:.2f} |"
        )
    hardest = sorted(lesson.profiles["missing_prereq"].missing_prerequisite)[0]
    lines += [
        "",
        f"## Branch labels on retries (first `{hardest}` step)",
        "",
        "The same step after the learner has missed it 0, 1 or 2 times in a row (after 3, "
        "the tutor must take over). Each cell is the label and the advantage of asking. "
        "Not reached means the learner almost never misses that often.",
        "",
        "| Learner | 0 misses | 1 miss | 2 misses |",
        "|---|---|---|---|",
    ]
    for learner in LEARNERS:
        cells = []
        for misses in range(3):
            env = after_misses(lesson, learner, hardest, misses, seed)
            if env is None:
                cells.append("not reached")
                continue
            label = branch_label(env, teacher_rule, samples=128)
            cells.append(f"{label['label']} ({label['ask_advantage']:+.2f})")
        lines.append(f"| {learner} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--lesson", choices=("linear_equations", "prm800k"), default="linear_equations"
    )
    parser.add_argument("--episodes", type=int, default=9000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.lesson == "prm800k":
        from .prm800k import load_lesson

        lesson = load_lesson()
    else:
        lesson = LINEAR_EQUATIONS
    text = report(args.episodes, args.seed, lesson=lesson)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
