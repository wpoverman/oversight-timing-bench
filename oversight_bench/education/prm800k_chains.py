"""Build one tutor chain per PRM800K problem, split into train and test problems.

It covers every problem that has a correct phase 1 solution
(see docs/archive/education-scaling-plan.md):

- one path per problem: the earliest phase 1 record (by timestamp) that ends in
  `solution`, from either phase 1 file;
- the candidates graders rated wrong (-1) at a step become that step's pitfalls;
- a step whose own text graders rated wrong is dropped, as with problem C's step 7;
- the split is MATH's own train/test split (prm800k/math_splits), so every chain of
  a problem lands on the same side.

Load-bearing labels are left as None for now: the automatic rule (decision 5) did not
match the hand labels, and language-model labels are still to come. A step's skill is
its problem's subject.

    python -m oversight_bench.education.prm800k_chains path/to/prm800k

writes data/prm800k_chains_train.json, data/prm800k_chains_test.json,
prm800k_chains.csv (one row per problem) and prm800k_chains_steps.csv (one row per
step), for browsing. `--levels 1` keeps only MATH level 1 problems and adds `_L1` to
every file name.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .graph import Problem
from .prm800k import make_problem
from .prm800k_index import load_splits, problem_key, require_downloaded

DATA = Path(__file__).parent / "data"
PHASE1_FILES = ("phase1_train", "phase1_test")


def _kept_text(step: dict) -> tuple[str, int | None]:
    """The text the solution continued with, and the rating graders gave it."""
    if step["chosen_completion"] is None:
        human = step["human_completion"]
        # graders sometimes re-rated a grader-written step later (problem C's step 7)
        rating = human.get("corrected_rating")
        return human["text"], human.get("rating") if rating is None else rating
    chosen = step["completions"][step["chosen_completion"]]
    return chosen["text"], chosen["rating"]


def chain(record: dict, info: dict) -> dict:
    steps, dropped = [], 0
    for step in record["label"]["steps"]:
        text, rating = _kept_text(step)
        if rating == -1:
            dropped += 1
            continue
        wrong = [c["text"] for c in step["completions"] or [] if c["rating"] == -1]
        steps.append(
            {
                "text": text,
                "skill": info["subject"],
                "load_bearing": None,
                "wrong": list(dict.fromkeys(wrong)),
            }
        )
    return {
        "id": info["problem_id"],
        "subject": info["subject"],
        "level": info["level"],
        "problem": record["question"]["problem"],
        "answer": record["question"]["ground_truth_answer"],
        "timestamp": record["timestamp"],
        "dropped_steps": dropped,
        "steps": steps,
    }


def build(root: Path, levels: set[int] | None = None) -> dict[str, dict]:
    splits = load_splits(root)
    if not splits:
        raise SystemExit(f"No math_splits under {root}; subject and split are needed")
    earliest: dict[str, tuple[dict, dict]] = {}
    digests = {}
    for name in PHASE1_FILES:
        path = root / "prm800k" / "data" / f"{name}.jsonl"
        require_downloaded(path)
        raw = path.read_bytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
        for line in raw.decode("utf-8").splitlines():
            record = json.loads(line)
            if record["label"]["finish_reason"] != "solution":
                continue
            info = splits.get(problem_key(record["question"]["problem"]))
            if info is None or (levels and info["level"] not in levels):
                continue
            key = info["problem_id"]
            if key not in earliest or record["timestamp"] < earliest[key][0]["timestamp"]:
                earliest[key] = (record, info)
    out = {}
    for split in ("train", "test"):
        problems = [
            chain(record, info)
            for record, info in sorted(earliest.values(), key=lambda pair: pair[1]["problem_id"])
            if info["split"] == split
        ]
        out[split] = {
            "source": "PRM800K phase 1 (github.com/openai/prm800k, MIT license)",
            "source_sha256": digests,
            "split": split,
            "problems": problems,
        }
    return out


def load_problems(split: str, path: Path | None = None) -> tuple[Problem, ...]:
    path = path or DATA / f"prm800k_chains_{split}.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(make_problem(entry) for entry in data["problems"])


def write_csv(data: dict[str, dict], path: Path) -> None:
    fields = [
        "split",
        "id",
        "subject",
        "level",
        "steps",
        "steps_with_wrong",
        "wrong_candidates",
        "dropped_steps",
        "answer",
        "problem",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split, payload in data.items():
            for entry in payload["problems"]:
                writer.writerow(
                    {
                        "split": split,
                        "id": entry["id"],
                        "subject": entry["subject"],
                        "level": entry["level"],
                        "steps": len(entry["steps"]),
                        "steps_with_wrong": sum(bool(s["wrong"]) for s in entry["steps"]),
                        "wrong_candidates": sum(len(s["wrong"]) for s in entry["steps"]),
                        "dropped_steps": entry["dropped_steps"],
                        "answer": entry["answer"],
                        "problem": entry["problem"],
                    }
                )


def write_steps_csv(data: dict[str, dict], path: Path) -> None:
    fields = [
        "split",
        "id",
        "subject",
        "level",
        "step",
        "load_bearing",
        "wrong_count",
        "text",
        "wrong",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split, payload in data.items():
            for entry in payload["problems"]:
                for number, step in enumerate(entry["steps"], start=1):
                    writer.writerow(
                        {
                            "split": split,
                            "id": entry["id"],
                            "subject": entry["subject"],
                            "level": entry["level"],
                            "step": number,
                            "load_bearing": ""
                            if step["load_bearing"] is None
                            else step["load_bearing"],
                            "wrong_count": len(step["wrong"]),
                            "text": step["text"],
                            "wrong": "\n---\n".join(step["wrong"]),
                        }
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path, help="the prm800k clone")
    parser.add_argument("--csv", type=Path, default=Path("prm800k_chains.csv"))
    parser.add_argument("--levels", type=int, nargs="+", help="keep only these MATH levels")
    args = parser.parse_args()
    levels = set(args.levels or ())
    suffix = "_L" + "".join(str(level) for level in sorted(levels)) if levels else ""
    data = build(args.root, levels)
    DATA.mkdir(exist_ok=True)
    for split, payload in data.items():
        path = DATA / f"prm800k_chains{suffix}_{split}.json"
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        steps = sum(len(p["steps"]) for p in payload["problems"])
        print(f"Wrote {path}: {len(payload['problems'])} problems, {steps} steps")
    csv_path = args.csv.with_name(args.csv.stem + suffix + args.csv.suffix)
    steps_path = csv_path.with_name(csv_path.stem + "_steps" + csv_path.suffix)
    write_csv(data, csv_path)
    write_steps_csv(data, steps_path)
    print(f"Wrote {csv_path} and {steps_path}")


if __name__ == "__main__":
    main()
