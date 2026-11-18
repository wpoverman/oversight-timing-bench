"""One table from the saved rule scores and the Tinker run on the same test problems"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import hard_set
from .rule_scores import report


def files() -> list[Path]:
    name = hard_set.name()
    return [
        Path(f"artifacts/education-rules-{name}-test-sessions.json"),
        Path(f"artifacts/education-tinker-{name}-sessions.json"),
    ]


def load(path: Path) -> dict:
    saved = json.loads(path.read_text(encoding="utf-8"))
    # the Tinker run keeps its test episodes under one key
    return saved["test"] if "status" in saved else saved


def merge(runs: list[dict]) -> tuple[dict, int]:
    # later files win on a shared tutor and every tutor keeps the common trials
    results = {name: by_problem for saved in runs for name, by_problem in saved.items()}
    problems = set.intersection(*(set(by_problem) for by_problem in results.values()))
    trials = min(len(episodes) for r in results.values() for episodes in r.values())
    merged = {
        name: {problem: by_problem[problem][:trials] for problem in sorted(problems)}
        for name, by_problem in results.items()
    }
    return merged, trials


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--level", type=int, choices=(4, 5), default=hard_set.LEVEL)
    args = parser.parse_args()
    args.files = args.files or files()
    results, trials = merge([load(path) for path in args.files])
    count = len(next(iter(results.values())))
    print(f"{count} problems  {trials} trials each\n")
    print("\n".join(report(results, trials)))


if __name__ == "__main__":
    main()
