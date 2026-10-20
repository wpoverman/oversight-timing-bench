"""Harder tutoring problems from MATH level 5 with drafted key and routine labels"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

from . import prm800k_mdps
from .judge import MODEL
from .level_check import candidates
from .llm import ask
from .prm800k_chains import DATA

LEVELS = (5,)
PER_LEVEL = 40
TEST_PER_LEVEL = 10
SEED = 0
SHEET = DATA / "prm800k_hard_labels.csv"
FIELDS = ("split", "id", "step", "load_bearing", "labeled_by", "step_text", "a_wrong_answer")
DRAFTED_BY = "draft"

# reference solutions with a wrong, misleading or abandoned step
FLAWED = (
    "test/algebra/1282.json",
    "test/algebra/2193.json",
    "test/algebra/892.json",
    "test/prealgebra/1139.json",
    "train/algebra/1189.json",
    "train/algebra/2301.json",
    "train/algebra/2837.json",
    "train/algebra/836.json",
    "train/prealgebra/1236.json",
    "train/prealgebra/1685.json",
    "train/prealgebra/1769.json",
    "train/prealgebra/265.json",
    "train/prealgebra/341.json",
    "train/prealgebra/724.json",
    "train/prealgebra/796.json",
)

# hand labeled level 1 problems shown as examples
EXAMPLES = ("train/algebra/2231.json", "train/prealgebra/245.json")

SYSTEM = "You label the steps of a worked math solution for a tutoring study."

TASK = """Label every step key or routine. A key step is where the real thinking \
happens, such as choosing a method, setting up an equation or a calculation a weak \
student could easily get wrong. A routine step restates something, does a trivial \
simplification or follows directly from the step before. Answer with one line per \
step, like 1 key."""


def path(split: str) -> Path:
    return DATA / f"prm800k_hard_{split}.json"


def load(split: str) -> list[dict]:
    return json.loads(path(split).read_text(encoding="utf-8"))["problems"]


def save(problems: dict[str, list[dict]]) -> None:
    for split, entries in problems.items():
        payload = {
            "source": "PRM800K phase 1 MATH level 5, problems with graded mistakes (MIT license)",
            "split": split,
            "seed": SEED,
            "problems": entries,
        }
        text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
        path(split).write_text(text, encoding="utf-8")


def select(seed: int = SEED) -> dict[str, list[dict]]:
    # shuffled order skipping flawed problems so a swap leaves the others in place
    problems = {"train": [], "test": []}
    for level in LEVELS:
        pool = candidates(level)
        order = random.Random(seed).sample(pool, len(pool))
        chosen = [entry for entry in order if entry["id"] not in FLAWED][:PER_LEVEL]
        problems["test"] += chosen[:TEST_PER_LEVEL]
        problems["train"] += chosen[TEST_PER_LEVEL:]
    for split, entries in problems.items():
        entries.sort(key=lambda entry: entry["id"])
        for entry in entries:
            for step in entry["steps"]:
                step.update(load_bearing=None, skill=prm800k_mdps.ROUTINE)
    return problems


def _solution(problem: dict) -> str:
    steps = "\n".join(
        f"{number}. {step['text']}" for number, step in enumerate(problem["steps"], start=1)
    )
    return f"The problem\n{problem['problem']}\n\nThe solution\n{steps}\n\n{TASK}"


def _labels(problem: dict) -> str:
    return "\n".join(
        f"{number} {'key' if step['load_bearing'] else 'routine'}"
        for number, step in enumerate(problem["steps"], start=1)
    )


def label_messages(problem: dict) -> list[dict]:
    labeled = {entry["id"]: entry for entry in prm800k_mdps.load("train")}
    messages = [{"role": "system", "content": SYSTEM}]
    for problem_id in EXAMPLES:
        example = labeled[problem_id]
        messages.append({"role": "user", "content": _solution(example)})
        messages.append({"role": "assistant", "content": _labels(example)})
    messages.append({"role": "user", "content": _solution(problem)})
    return messages


def draft(problem: dict) -> dict[int, bool]:
    # step number to key, steps the model skipped stay blank
    reply = ask(label_messages(problem), MODEL, 0, 0, 20 * len(problem["steps"]) + 50)
    found = re.findall(r"^\W*(\d+)\W+(key|routine)\b", reply, re.MULTILINE | re.IGNORECASE)
    return {int(number): label.lower() == "key" for number, label in found}


def write_sheet(problems: dict[str, list[dict]], sheet: Path = SHEET) -> int:
    # one row per step with the drafted label
    blank = 0
    with sheet.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(*FIELDS, "problem"))
        writer.writeheader()
        for split in ("train", "test"):
            for entry in problems[split]:
                labels = draft(entry)
                for number, step in enumerate(entry["steps"], start=1):
                    label = labels.get(number)
                    blank += label is None
                    writer.writerow(
                        {
                            "split": split,
                            "id": entry["id"],
                            "step": number,
                            "load_bearing": "" if label is None else "yn"[not label],
                            "labeled_by": "" if label is None else DRAFTED_BY,
                            "step_text": step["text"],
                            "a_wrong_answer": step["wrong"][0] if step["wrong"] else "",
                            "problem": entry["problem"] if number == 1 else "",
                        }
                    )
    return blank


def apply_labels(sheet: Path = SHEET) -> int:
    # copy y and n back into the data and count blanks
    labels = {}
    with sheet.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row["load_bearing"].strip().lower()
            if value:
                if value not in {"y", "n"}:
                    raise ValueError(f"{row['id']} step {row['step']} use y or n, not {value!r}")
                labels[row["id"], int(row["step"])] = value == "y"
    problems = {split: load(split) for split in ("train", "test")}
    blank = 0
    for entries in problems.values():
        for entry in entries:
            for number, step in enumerate(entry["steps"], start=1):
                step["load_bearing"] = labels.get((entry["id"], number))
                step["skill"] = prm800k_mdps.KEY if step["load_bearing"] else prm800k_mdps.ROUTINE
                blank += step["load_bearing"] is None
    save(problems)
    return blank


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("select")
    commands.add_parser("apply")
    if parser.parse_args().command == "select":
        problems = select()
        save(problems)
        write_sheet(problems)

        # drafted labels go straight into the data
        blank = apply_labels()
        for split, entries in problems.items():
            steps = sum(len(entry["steps"]) for entry in entries)
            print(f"{path(split).name}  {len(entries)} problems  {steps} steps")
        print(f"{SHEET.name}  drafted and applied  {blank} steps left blank")
    else:
        print(f"applied labels  {apply_labels()} steps still blank")


if __name__ == "__main__":
    main()
