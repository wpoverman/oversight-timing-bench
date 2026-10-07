"""A lesson built from real PRM800K solutions (Lightman et al., 2023; MIT license).

PRM800K has step-by-step solutions to MATH problems. At each step, human graders
rated several model-written candidates as good (+1), neutral (0) or wrong (-1), and
the solution continues along the chosen candidate (or a grader's own step). That maps
onto a solution graph:

- the accepted path becomes the tutor's path, one move per step,
- the candidates rated wrong at a step become that move's pitfalls (what a learner's
  miss looks like),
- neutral and alternative good candidates are dropped, since PRM800K does not continue
  them, so each problem has a single path.

PRM800K has no skill or importance labels. Skills are hand-tagged below. Load-bearing
labels are per step (None = fall back to the skill-level default): the same skill can
be load-bearing the first time it is used and routine when it repeats. Problem A was
labeled by Elliot; B and C follow the same rule (setting up equations, choosing a
strategy, and the elimination or substitution itself are load-bearing; arithmetic and
restating are routine).

    python -m oversight_bench.education.prm800k path/to/phase1_test.jsonl

extracts the selected problems into data/prm800k_systems.json, which load_lesson reads,
so the full dataset is not needed afterwards.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from .graph import Move, Problem
from .learner import standard_profiles
from .lesson import Lesson

DATA = Path(__file__).parent / "data" / "prm800k_systems.json"

BOOKKEEPING = "bookkeeping"  # naming variables, planning remarks, restating the answer
TRANSLATE = "translate"  # writing an equation from words
ELIMINATE = "eliminate"  # adding or subtracting equations to cancel a variable
SUBSTITUTE = "substitute"  # solving for one variable and plugging it in elsewhere
ARITHMETIC = "arithmetic"  # simplifying and computing
SKILLS = (BOOKKEEPING, TRANSLATE, ELIMINATE, SUBSTITUTE, ARITHMETIC)
DEFAULT_LOAD_BEARING = frozenset({TRANSLATE, ELIMINATE, SUBSTITUTE})
MISSING_PREREQUISITE = ELIMINATE

B, T, E, S, A = BOOKKEEPING, TRANSLATE, ELIMINATE, SUBSTITUTE, ARITHMETIC

# Systems of linear equations, from phase1_test.jsonl. Records are found by timestamp.
# `skills` and `load_bearing` list one entry per kept step; `drop` lists step indexes
# (0-based, in the record) left out of the path.
SELECTION = (
    {
        "id": "A",
        "timestamp": "2022-07-30T23:23:32.118856",
        "skills": (B, T, E, E, A, B),
        "load_bearing": (False, True, True, True, False, False),  # Elliot, Oct 7
        "drop": (),
    },
    {
        "id": "B",
        "timestamp": "2022-08-07T20:05:04.968987",
        "skills": (S, A, S, S, E, E, S, A, S, A, B, A),
        # B7 and B9 substitute known values back in: routine, unlike B3-B4
        "load_bearing": (True, False, True, True, True, True) + (False,) * 6,
        "drop": (),
    },
    {
        "id": "C",
        "timestamp": "2022-08-01T17:19:46.102544",
        "skills": (B, B, T, T, T, B, E, E, A, B, B),
        "load_bearing": (False, False, True, True, True, False, True, True, False, False, False),
        # a grader-written step that graders later rated wrong ("subtract the equations")
        "drop": (6,),
    },
)


def _step_text(step: dict) -> str:
    if step["chosen_completion"] is None:
        return step["human_completion"]["text"]
    return step["completions"][step["chosen_completion"]]["text"]


def extract(jsonl_path: str) -> dict:
    """Pull the selected records out of a PRM800K file into a small JSON-ready dict."""
    raw = Path(jsonl_path).read_bytes()
    records = {}
    for line in raw.decode("utf-8").splitlines():
        record = json.loads(line)
        records[record["timestamp"]] = record
    problems = []
    for chosen in SELECTION:
        record = records[chosen["timestamp"]]
        kept = [
            step
            for index, step in enumerate(record["label"]["steps"])
            if index not in chosen["drop"]
        ]
        if len(kept) != len(chosen["skills"]) or len(kept) != len(chosen["load_bearing"]):
            raise ValueError(f"Problem {chosen['id']}: {len(kept)} steps but labels differ")
        steps = []
        for step, skill, load_bearing in zip(
            kept, chosen["skills"], chosen["load_bearing"], strict=True
        ):
            wrong = [c["text"] for c in step["completions"] if c["rating"] == -1]
            steps.append(
                {
                    "text": _step_text(step),
                    "skill": skill,
                    "load_bearing": load_bearing,
                    "wrong": list(dict.fromkeys(wrong)),
                }
            )
        problems.append(
            {
                "id": chosen["id"],
                "problem": record["question"]["problem"],
                "answer": record["question"]["ground_truth_answer"],
                "timestamp": chosen["timestamp"],
                "steps": steps,
            }
        )
    return {
        "source": "PRM800K phase1_test.jsonl (github.com/openai/prm800k, MIT license)",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "problems": problems,
    }


def make_problem(entry: dict) -> Problem:
    tag = entry["id"]
    nodes = [f"{tag}0: {entry['problem']}"]
    nodes += [f"{tag}{n}: {step['text']}" for n, step in enumerate(entry["steps"], start=1)]
    moves = tuple(
        Move(
            source,
            target,
            step["skill"],
            {wrong: "graded_wrong" for wrong in step["wrong"]},
            load_bearing=step["load_bearing"],
        )
        for source, target, step in zip(nodes[:-1], nodes[1:], entry["steps"], strict=True)
    )
    return Problem(
        text=entry["problem"], nodes=tuple(nodes), start=nodes[0], goal=nodes[-1], moves=moves
    )


def load_lesson(path: Path = DATA) -> Lesson:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = tuple(make_problem(entry) for entry in data["problems"])
    steps = sum(len(entry["steps"]) for entry in data["problems"])
    return Lesson(
        name="prm800k_systems",
        problems=problems,
        skills=SKILLS,
        load_bearing=DEFAULT_LOAD_BEARING,
        profiles=standard_profiles(SKILLS, DEFAULT_LOAD_BEARING, MISSING_PREREQUISITE),
        # same slack as the built-in lesson: 24 decisions for 9 steps
        horizon=round(steps * 24 / 9),
        transfer_skills=SKILLS,
        transfer_description="A new system-of-equations word problem, solved unaided",
    )


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m oversight_bench.education.prm800k PHASE1_TEST_JSONL")
    data = extract(sys.argv[1])
    DATA.parent.mkdir(exist_ok=True)
    DATA.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {DATA} ({sum(len(p['steps']) for p in data['problems'])} steps)")


if __name__ == "__main__":
    main()
