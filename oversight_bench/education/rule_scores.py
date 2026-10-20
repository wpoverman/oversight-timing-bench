"""Fixed rules and a chat model tutor scored on every problem with shared trials and intervals"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from . import hard_set, prm800k_mdps
from .chat_tutor import ChatTutor
from .llm_env import RULES, KnowsLabels, run_episode, try_once
from .student import Persona, chosen_persona

TRIALS = 2
RESAMPLES = 2000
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


def per_problem(runs: dict[str, list[dict]], key: str = "utility") -> list[float]:
    return [_mean([run[key] for run in episodes]) for episodes in runs.values()]


def report(results: dict, trials: int) -> list[str]:
    lines = [f"{'tutor':<20} utility  95% interval      misses  asks  plays  trial gap"]
    for name, runs in results.items():
        values = per_problem(runs)
        low, high = interval(values)
        episodes = [run for episodes in runs.values() for run in episodes]
        count = len(episodes)
        # same tutor on other trials shows how much is luck
        by_trial = [
            _mean([episodes[trial]["utility"] for episodes in runs.values()])
            for trial in range(trials)
        ]
        gap = max(by_trial) - min(by_trial)
        lines.append(
            f"{name:<20} {_mean(values):7.2f}  [{low:6.2f}, {high:6.2f}]  "
            f"{sum(r['misses'] for r in episodes) / count:6.1f}  "
            f"{sum(r['asks'] for r in episodes) / count:4.1f}  "
            f"{sum(r['plays'] for r in episodes) / count:5.1f}  {gap:9.2f}"
        )

    # paired differences against the best tutor
    best = max(results, key=lambda name: _mean(per_problem(results[name])))
    lines += ["", f"paired difference from {best}"]
    for name in results:
        if name == best:
            continue
        values = [
            mine - theirs
            for mine, theirs in zip(per_problem(results[name]), per_problem(results[best]))
        ]
        low, high = interval(values)
        lines.append(f"{name:<20} {_mean(values):7.2f}  [{low:6.2f}, {high:6.2f}]")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--level1", action="store_true")
    parser.add_argument("--tutor", help="chat model to add as a tutor")
    args = parser.parse_known_args()[0]
    persona = chosen_persona()
    source = prm800k_mdps if args.level1 else hard_set
    problems = source.load(args.split)[: args.limit]

    print(f"{len(problems)} {args.split} problems  {args.trials} trials  student {persona.name}")
    # always_ask and never_ask are already beaten so only the best rule stays
    policies = {"try_once": try_once, "knows_labels": KnowsLabels()}
    if args.tutor:
        tutor = ChatTutor(args.tutor)
        policies[args.tutor] = tutor
    results = score(problems, persona, args.trials, policies)
    lines = report(results, args.trials)
    print("\n" + "\n".join(lines))
    if args.tutor:
        print(f"\n{args.tutor} replies that were not ASK or PLAY  {tutor.invalid}")

    # every episode saved for later analysis
    name = f"education-rules-{'level1' if args.level1 else 'hard'}-{args.split}.json"
    OUT.mkdir(exist_ok=True)
    saved = {
        rule: {
            problem: [{k: v for k, v in run.items() if k != "trace"} for run in episodes]
            for problem, episodes in runs.items()
        }
        for rule, runs in results.items()
    }
    (OUT / name).write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
    print(f"\nsaved {OUT / name}")


if __name__ == "__main__":
    main()
