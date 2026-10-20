"""How far the judge lets one student step skip ahead, with every big skip printed to check"""

from __future__ import annotations

import argparse
from collections import Counter

from . import hard_set
from .llm_env import run_episode, try_once
from .student import chosen_persona

BIG = 3


def main(trials: int = 2) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_known_args()[0]
    persona = chosen_persona()

    counts = Counter()
    for problem in hard_set.load("train")[: args.limit]:
        steps = [step["text"] for step in problem["steps"]]
        for trial in range(trials):
            episode = run_episode(problem, try_once, trial, persona)
            for event in episode["trace"]:
                if event["action"] != "ASK":
                    continue
                counts["wrong" if not event["correct"] else event["covered"]] += 1
                if event["correct"] and event["covered"] >= BIG:
                    # the reference steps this one step was credited with
                    first, last = event["step"], event["step"] + event["covered"]
                    print(f"{problem['id']} trial {trial} covered {event['covered']}")
                    print(f"  student    {event['text']}")
                    print(f"  reference  {steps[first]}")
                    print(f"  through    {steps[last - 1]}")
                    print()

    print("asks by steps covered")
    for key in sorted(counts, key=lambda key: (key == "wrong", key)):
        print(f"  {key:>5}  {counts[key]}")


if __name__ == "__main__":
    main()
