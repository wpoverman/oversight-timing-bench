"""Fixed rules and a chat model tutor scored on every problem with shared trials and intervals"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from . import hard_set, prm800k_mdps
from .chat_tutor import ChatTutor, HistoryChatTutor
from .llm_env import RULES, KnowsLabels, always_ask, importance, never_ask, run_episode, try_once
from .session import STUDENTS, chosen_size, chosen_students, score_sessions
from .student import Persona, chosen_persona

TRIALS = 2
RESAMPLES = 2000

# asking once beats showing right away above this first try success, from Will's check
WINS_ABOVE = 0.2
OUT = Path("artifacts")


def score(problems: list[dict], persona: Persona, trials: int, policies: dict = RULES) -> dict:
    # every tutor sees the same problems and trial numbers
    results = {name: {} for name in policies}
    for number, problem in enumerate(problems, start=1):
        for name, policy in policies.items():
            if hasattr(policy, "for_problem"):
                policy = policy.for_problem(problem)
            results[name][problem["id"]] = [
                run_episode(problem, policy, trial, persona) for trial in range(trials)
            ]
        means = "  ".join(
            f"{name} {_mean([r['utility'] for r in results[name][problem['id']]]):6.2f}"
            for name in policies
        )
        print(f"  {number:>2}/{len(problems)}  {problem['id']:<36} {means}", flush=True)
    return results


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def interval(values: list[float], seed: int = 0) -> tuple[float, float]:
    # resample problems for a 95 percent interval
    rng = random.Random(seed)
    means = sorted(_mean([rng.choice(values) for _ in values]) for _ in range(RESAMPLES))
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def stored(run: dict) -> dict:
    # each choice kept as step, action and verdict so a run can be rescored later
    kept = {key: value for key, value in run.items() if key != "trace"}
    if "trace" in run:
        kept["moves"] = [
            [e.get("problem", 0), e["step"], e["action"], e.get("correct"), e.get("covered")]
            for e in run["trace"]
        ]
    return kept


# names in runs saved before the rename
OLD_NAMES = {"tutor": "tutor_score"}


def value(run: dict, key: str) -> float:
    return run[key] if key in run else run[OLD_NAMES[key]]


def has(run: dict, key: str) -> bool:
    return key in run or OLD_NAMES.get(key, key) in run


def per_problem(runs: dict[str, list[dict]], key: str = "utility") -> list[float]:
    return [_mean([value(run, key) for run in runs[unit]]) for unit in sorted(runs)]


def _interval_text(values: list[float], dependent: bool) -> str:
    if dependent:
        return "[not independent]"
    low, high = interval(values)
    return f"[{low:6.2f}, {high:6.2f}]"


def _overlapping_sessions(results: dict) -> bool:
    return any(
        "by_problem" in run for units in results.values() for runs in units.values() for run in runs
    )


def report(results: dict, trials: int) -> list[str]:
    dependent = _overlapping_sessions(results)
    lines = [f"{'tutor':<20} utility  95% interval      misses  asks  plays  trial gap"]
    if dependent:
        lines.append(
            "Overlapping sessions reuse problems: descriptive means only; no IID confidence interval."
        )
    for name, runs in results.items():
        values = per_problem(runs)
        episodes = [run for episodes in runs.values() for run in episodes]
        count = len(episodes)
        # same tutor on other trials shows how much is luck
        by_trial = [
            _mean([episodes[trial]["utility"] for episodes in runs.values()])
            for trial in range(trials)
        ]
        gap = max(by_trial) - min(by_trial)
        lines.append(
            f"{name:<20} {_mean(values):7.2f}  {_interval_text(values, dependent)}  "
            f"{sum(r['misses'] for r in episodes) / count:6.1f}  "
            f"{sum(r['asks'] for r in episodes) / count:4.1f}  "
            f"{sum(r['plays'] for r in episodes) / count:5.1f}  {gap:9.2f}"
        )

    lines += paired(results, "utility")
    lines += adaptation(results)

    # first choice on each step against the labels for runs that kept it
    scored = {
        name: runs
        for name, runs in results.items()
        if all(has(run, "tutor") for episodes in runs.values() for run in episodes)
    }
    if scored:
        lines += ["", f"{'first-choice label':<20} score    95% interval      key steps by student"]
        for name, runs in scored.items():
            values = per_problem(runs, "tutor")
            episodes = [run for episodes in runs.values() for run in episodes]
            key = _mean([run.get("student_key_steps", 0) for run in episodes])
            lines.append(
                f"{name:<20} {_mean(values):7.2f}  {_interval_text(values, dependent)}  {key:20.1f}"
            )
        lines += paired(scored, "tutor")

    # the other two rewards for runs that kept them
    for key in ("utility_key", "utility_tutor", "utility_key_tutor"):
        kept = {
            name: runs
            for name, runs in results.items()
            if all(has(run, key) for episodes in runs.values() for run in episodes)
        }
        if not kept:
            continue
        lines += ["", f"{key:<20} score    95% interval"]
        for name, runs in kept.items():
            values = per_problem(runs, key)
            lines.append(f"{name:<20} {_mean(values):7.2f}  {_interval_text(values, dependent)}")
        lines += paired(kept, key)

    # sessions show whether the tutor does better as it learns the student
    runs = [run for runs in results.values() for episodes in runs.values() for run in episodes]
    if runs and all("by_problem" in run for run in runs):
        size = len(runs[0]["by_problem"])
        header = "  ".join(f"problem {k + 1:>2}" for k in range(size))
        lines += ["", f"{'utility by position':<20} {header}"]
        for name, by_unit in results.items():
            episodes = [run for runs in by_unit.values() for run in runs]
            means = [_mean([run["by_problem"][k] for run in episodes]) for k in range(size)]
            lines.append(f"{name:<20} " + "  ".join(f"{mean:10.2f}" for mean in means))
    return lines


def key_steps() -> dict[str, list[bool]]:
    # which steps of every hard set problem are annotated as key
    return {
        problem["id"]: [importance(step) > 0 for step in problem["steps"]]
        for split in ("train", "test")
        for problem in hard_set.load(split)
    }


def first_choices(run: dict, keys: dict) -> dict:
    # first choice and its verdict on each key step that got a choice
    seen: dict = {}
    for number, step, action, correct, _ in run["moves"]:
        marks = keys.get(run["problems"][number], [])
        if (number, step) not in seen and step < len(marks) and marks[step]:
            seen[(number, step)] = (action, correct)
    return seen


def adaptation(results: dict, keys: dict | None = None) -> list[str]:
    # how often each tutor asks first on key steps for each student
    runs = [
        run for by_unit in results.values() for episodes in by_unit.values() for run in episodes
    ]
    if not runs or not all({"moves", "problems", "student"} <= set(run) for run in runs):
        return []
    keys = key_steps() if keys is None else keys
    students = sorted({run["student"] for run in runs})

    def row(name: str, flags: dict) -> str:
        cells = [f"{_mean(flags[s]):14.0%}" if flags[s] else f"{'none':>14}" for s in students]
        return f"{name:<20} " + "  ".join(cells)

    header = "  ".join(f"{student:>14}" for student in students)
    lines = ["", f"{'asks first on key':<20} {header}"]
    # the share of key steps where asking once was worth it for that student
    if "try_once" in results:
        wins: dict = {student: [] for student in students}
        for episodes in results["try_once"].values():
            tries: dict = {}
            for run in episodes:
                for place, (_, correct) in first_choices(run, keys).items():
                    tries.setdefault(place, []).append(bool(correct))
            wins[episodes[0]["student"]] += [_mean(t) > WINS_ABOVE for t in tries.values()]
        lines.append(row("asking wins", wins))
    for name, by_unit in results.items():
        asked: dict = {student: [] for student in students}
        for episodes in by_unit.values():
            for run in episodes:
                firsts = first_choices(run, keys).values()
                asked[run["student"]] += [action == "ASK" for action, _ in firsts]
        lines.append(row(name, asked))
    return lines


def paired(results: dict, key: str) -> list[str]:
    # paired differences against the best tutor
    units = [set(runs) for runs in results.values()]
    if not units or any(unit != units[0] for unit in units):
        raise ValueError("Paired comparisons require identical evaluation units")
    dependent = _overlapping_sessions(results)
    best = max(results, key=lambda name: _mean(per_problem(results[name], key)))
    lines = ["", f"paired difference from {best}"]
    theirs = per_problem(results[best], key)
    for name in results:
        if name == best:
            continue
        values = [mine - other for mine, other in zip(per_problem(results[name], key), theirs)]
        lines.append(f"{name:<20} {_mean(values):7.2f}  {_interval_text(values, dependent)}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--level1", action="store_true")
    # named here so --level 4 is not read as an abbreviated --level1
    parser.add_argument("--level", type=int, choices=(4, 5), default=hard_set.LEVEL)
    parser.add_argument("--tutor", help="chat model to add as a tutor")
    parser.add_argument(
        "--history", action="store_true", help="the chat tutor keeps the whole episode as one chat"
    )
    args = parser.parse_known_args()[0]
    persona = chosen_persona()
    size = chosen_size()
    source = prm800k_mdps if args.level1 else hard_set
    problems = source.load(args.split)[: args.limit]

    students = [p.name for p in chosen_students()] if size > 1 else [persona.name]
    print(
        f"{len(problems)} {args.split} problems  {args.trials} trials  "
        f"sessions of {size}  students {', '.join(students)}"
    )
    # always_ask never shows by choice like a tutor that is banned from giving answers
    policies = {
        "never_ask": never_ask,
        "always_ask": always_ask,
        "try_once": try_once,
        "knows_labels": KnowsLabels(),
    }
    if args.tutor:
        tutor = HistoryChatTutor(args.tutor) if args.history else ChatTutor(args.tutor)
        policies[args.tutor + ("+history" if args.history else "")] = tutor
    if size > 1:
        results = score_sessions(problems, chosen_students(), args.trials, policies, size)
    else:
        results = score(problems, persona, args.trials, policies)
    lines = report(results, args.trials)
    print("\n" + "\n".join(lines))
    if args.tutor:
        print(f"\n{args.tutor} replies that were not ASK or PLAY  {tutor.invalid}")

    # every episode saved for later analysis
    sessions = "-sessions" if size > 1 else ""
    history = "-history" if args.history else ""
    # other students get their own file so the default student's runs stay
    kids = "" if students == list(STUDENTS) else "-" + "+".join(students).replace(":", "-")
    name = f"education-rules-{'level1' if args.level1 else hard_set.name()}-{args.split}{sessions}{history}{kids}.json"
    OUT.mkdir(exist_ok=True)
    saved = {
        rule: {problem: [stored(run) for run in episodes] for problem, episodes in runs.items()}
        for rule, runs in results.items()
    }
    (OUT / name).write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
    print(f"\nsaved {OUT / name}")


if __name__ == "__main__":
    main()
