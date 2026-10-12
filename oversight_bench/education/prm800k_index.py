"""Index a PRM800K checkout so the whole dataset can be browsed as spreadsheets.

PRM800K (github.com/openai/prm800k) stores its labels in four JSON Lines files, one
graded solution per line: prm800k/data/phase{1,2}_{train,test}.jsonl. The problems are
from MATH, and prm800k/math_splits/{train,test}.jsonl give each problem's subject,
difficulty level and split. The data files are Git LFS objects, so the clone needs
`git lfs install` first.

    python -m oversight_bench.education.prm800k_index path/to/prm800k --out prm800k_index
    python -m oversight_bench.education.prm800k_index path/to/prm800k --show test/algebra/1.json

The first command writes problems.csv (one row per problem) and solutions.csv (one row
per graded solution) and prints counts by subject and level. The second prints one
problem's graded solutions step by step, with every candidate's rating.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

PHASE_FILES = ("phase1_train", "phase1_test", "phase2_train", "phase2_test")
RATING = {1: "+1", 0: " 0", -1: "-1", None: " ?"}


def problem_key(text: str) -> str:
    return " ".join(text.split())


def require_downloaded(path: Path) -> None:
    """Without `git lfs pull`, a clone holds small pointer files instead of the data."""
    with path.open("rb") as handle:
        if handle.read(40).startswith(b"version https://git-lfs"):
            clone = path.parents[2]
            raise SystemExit(
                f"{path} is a Git LFS pointer, not the data. Run `git lfs pull` in {clone}"
            )


def load_splits(root: Path) -> dict[str, dict]:
    """MATH problems by text, with unique_id, subject, level and split."""
    problems = {}
    for split in ("train", "test"):
        path = root / "prm800k" / "math_splits" / f"{split}.jsonl"
        if not path.exists():
            continue
        require_downloaded(path)
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                problems[problem_key(row["problem"])] = {
                    "problem_id": row["unique_id"],
                    "subject": row["subject"],
                    "level": row["level"],
                    "split": split,
                }
    return problems


def data_files(root: Path) -> list[Path]:
    folder = root / "prm800k" / "data"
    if not folder.is_dir():
        folder = root
    paths = [folder / f"{name}.jsonl" for name in PHASE_FILES]
    found = [path for path in paths if path.exists()]
    if not found:
        raise SystemExit(f"No phase*_*.jsonl files under {folder}")
    for path in found:
        require_downloaded(path)
    return found


def candidates(step: dict) -> list[dict]:
    """A solution that ends in give_up has a last step with no candidates."""
    return step["completions"] or []


def summarize(record: dict, source: str, line: int, splits: dict[str, dict]) -> dict:
    question = record["question"]
    info = splits.get(problem_key(question["problem"]))
    if info is None:
        digest = hashlib.sha1(problem_key(question["problem"]).encode()).hexdigest()[:10]
        info = {"problem_id": f"unmatched/{digest}", "subject": "", "level": "", "split": ""}
    steps = record["label"]["steps"]
    wrong = [any(c["rating"] == -1 for c in candidates(step)) for step in steps]
    return {
        **info,
        "source": source,
        "line": line,
        "finish_reason": record["label"]["finish_reason"],
        "steps": len(steps),
        "steps_with_wrong_candidate": sum(wrong),
        "first_wrong_candidate_step": wrong.index(True) + 1 if any(wrong) else "",
        "steps_written_by_grader": sum(step["human_completion"] is not None for step in steps),
        "answer": question.get("ground_truth_answer", ""),
        "problem": question["problem"],
    }


def records(paths: list[Path]):
    for path in paths:
        with path.open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, start=1):
                yield path.stem, number, json.loads(line)


def build_index(root: Path, out: Path) -> tuple[list[dict], list[dict]]:
    splits = load_splits(root)
    solutions = [
        summarize(record, source, line, splits)
        for source, line, record in records(data_files(root))
    ]
    grouped = defaultdict(list)
    for row in solutions:
        grouped[row["problem_id"]].append(row)
    problems = []
    for problem_id, rows in sorted(grouped.items()):
        first = rows[0]
        problems.append(
            {
                "problem_id": problem_id,
                "split": first["split"],
                "subject": first["subject"],
                "level": first["level"],
                "graded_solutions": len(rows),
                "reached_an_answer": sum(row["finish_reason"] == "solution" for row in rows),
                "median_steps": statistics.median(row["steps"] for row in rows),
                "sources": " ".join(sorted({row["source"] for row in rows})),
                "answer": first["answer"],
                "problem": first["problem"],
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("solutions", solutions), ("problems", problems)):
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return problems, solutions


def print_summary(problems: list[dict], solutions: list[dict], splits_found: bool) -> None:
    print(f"{len(solutions)} graded solutions of {len(problems)} problems")
    for source, count in sorted(Counter(row["source"] for row in solutions).items()):
        print(f"  {source}: {count} solutions")
    if not splits_found:
        print("No math_splits files found, so subject and level are blank.")
        return
    by_subject = defaultdict(Counter)
    for row in problems:
        by_subject[row["subject"] or "(unmatched)"][row["level"]] += 1
    levels = sorted({row["level"] for row in problems if row["level"]}, key=str)
    print("\nProblems by subject and level:")
    print(f"{'subject':<24}" + "".join(f"{f'L{level}':>6}" for level in levels) + f"{'all':>7}")
    for subject in sorted(by_subject):
        counts = by_subject[subject]
        cells = "".join(f"{counts[level]:>6}" for level in levels)
        print(f"{subject:<24}{cells}{sum(counts.values()):>7}")


def show(root: Path, problem_id: str) -> None:
    splits = load_splits(root)
    matches = 0
    for source, line, record in records(data_files(root)):
        row = summarize(record, source, line, splits)
        if row["problem_id"] != problem_id:
            continue
        matches += 1
        if matches == 1:
            where = f" ({row['subject']}, level {row['level']}, {row['split']})"
            print(problem_id + (where if row["subject"] else ""))
            print(row["problem"])
            print(f"Answer: {row['answer']}")
        print(f"\n--- {source}.jsonl line {line}: {row['finish_reason']}")
        for number, step in enumerate(record["label"]["steps"], start=1):
            if step["chosen_completion"] is None and step["human_completion"]:
                print(f"{number:>3} [grader] {step['human_completion']['text']}")
            for index, candidate in enumerate(candidates(step)):
                mark = "*" if index == step["chosen_completion"] else " "
                print(f"{number:>3}{mark}[{RATING[candidate['rating']]}] {candidate['text']}")
    if not matches:
        raise SystemExit(f"No graded solutions for {problem_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path, help="the prm800k clone (or a folder of jsonl files)")
    parser.add_argument("--out", type=Path, default=Path("prm800k_index"))
    parser.add_argument("--show", metavar="PROBLEM_ID", help="print one problem's solutions")
    args = parser.parse_args()
    if args.show:
        show(args.root, args.show)
        return
    problems, solutions = build_index(args.root, args.out)
    print_summary(problems, solutions, bool(load_splits(args.root)))
    print(f"\nWrote {args.out / 'problems.csv'} and {args.out / 'solutions.csv'}")


if __name__ == "__main__":
    main()
