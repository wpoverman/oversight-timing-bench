"""Level 1 PRM800K problems as tutor MDPs split into train and test"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .env import HAND_OVER_COSTS
from .learner import standard_profiles
from .lesson import Lesson
from .prm800k import make_problem
from .prm800k_chains import DATA

KEY, ROUTINE = "key", "routine"
SKILLS = (KEY, ROUTINE)
TEST_SIZE = 10
SEED = 0
SHEET = Path("prm800k_mdps_labels.csv")


def path(split: str) -> Path:
    return DATA / f"prm800k_mdps_{split}.json"


def select(seed: int = SEED, test_size: int = TEST_SIZE) -> dict[str, list[dict]]:
    pool = []
    for split in ("train", "test"):
        data = json.loads((DATA / f"prm800k_chains_L1_{split}.json").read_text(encoding="utf-8"))
        pool += [
            {**entry, "source_split": split}
            for entry in data["problems"]
            if any(step["wrong"] for step in entry["steps"])
        ]
    pool.sort(key=lambda entry: entry["id"])
    random.Random(seed).shuffle(pool)
    return {"test": pool[:test_size], "train": pool[test_size:]}


def save(problems: dict[str, list[dict]]) -> None:
    for split, entries in problems.items():
        payload = {
            "source": "PRM800K phase 1 level 1, problems with graded mistakes (MIT license)",
            "split": split,
            "seed": SEED,
            "problems": entries,
        }
        text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
        path(split).write_text(text, encoding="utf-8")


def load(split: str) -> list[dict]:
    return json.loads(path(split).read_text(encoding="utf-8"))["problems"]


def write_sheet(problems: dict[str, list[dict]], sheet: Path) -> None:
    """Labeling sheet with one row per step"""
    fields = ["split", "id", "step", "load_bearing", "step_text", "a_wrong_answer", "problem"]
    with sheet.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split in ("train", "test"):
            for entry in problems[split]:
                for number, step in enumerate(entry["steps"], start=1):
                    label = step["load_bearing"]
                    writer.writerow(
                        {
                            "split": split,
                            "id": entry["id"],
                            "step": number,
                            "load_bearing": "" if label is None else "yn"[not label],
                            "step_text": step["text"],
                            "a_wrong_answer": step["wrong"][0] if step["wrong"] else "",
                            "problem": entry["problem"] if number == 1 else "",
                        }
                    )


def apply_labels(sheet: Path) -> int:
    """Copy labels from the sheet into the data and count unlabeled steps"""
    labels = {}
    with sheet.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row["load_bearing"].strip().lower()
            if value:
                if value not in {"y", "n", "yes", "no", "1", "0", "true", "false"}:
                    raise ValueError(f"{row['id']} step {row['step']}: use y or n, not {value!r}")
                labels[row["id"], int(row["step"])] = value in {"y", "yes", "1", "true"}
    problems = {split: load(split) for split in ("train", "test")}
    unlabeled = 0
    for entries in problems.values():
        for entry in entries:
            for number, step in enumerate(entry["steps"], start=1):
                step["load_bearing"] = labels.get((entry["id"], number))
                step["skill"] = {True: KEY, False: ROUTINE}.get(step["load_bearing"], ROUTINE)
                unlabeled += step["load_bearing"] is None
    save(problems)
    return unlabeled


def lessons(split: str) -> tuple[Lesson, ...]:
    """One lesson per labeled problem"""
    profiles = standard_profiles(SKILLS, frozenset({KEY}), KEY)
    out = []
    for entry in load(split):
        if any(step["load_bearing"] is None for step in entry["steps"]):
            raise ValueError(f"{entry['id']} has unlabeled steps; run `apply` first")
        out.append(
            Lesson(
                name=entry["id"],
                problems=(make_problem(entry),),
                skills=SKILLS,
                load_bearing=frozenset({KEY}),
                profiles=profiles,
                # same slack as the worksheet lesson
                horizon=round(len(entry["steps"]) * 24 / 9),
                transfer_skills=SKILLS,
                transfer_description=f"A problem like {entry['id']}, solved unaided",
            )
        )
    return tuple(out)


PUBLIC_POLICIES = ("never_ask", "always_ask", "ask_once_then_play")
GOLD_POLICIES = ("ask_on_load_bearing", "gold_group_history")
POLICIES = (*PUBLIC_POLICIES, *GOLD_POLICIES, "privileged_rule")


def run(episodes: int = 9000, seed: int = 0, eval_episodes: int = 300) -> dict:
    """Train the local tutor and score it with the fixed rules"""
    from . import policies

    pools = {split: lessons(split) for split in ("train", "test")}
    controller = policies.train(episodes, seed, lessons=pools["train"], costs=HAND_OVER_COSTS)
    contenders = {name: getattr(policies, name) for name in POLICIES}
    contenders["trained"] = controller.policy()
    results = {}
    for split, pool in pools.items():
        for name, policy in contenders.items():
            for learner in policies.LEARNERS:
                results[split, name, learner] = policies.evaluate(
                    policy, learner, eval_episodes, lessons=pool, costs=HAND_OVER_COSTS
                )
    return {"results": results, "weights": controller.weights, "episodes": episodes, "seed": seed}


def report(outcome: dict) -> str:
    from .policies import FEATURE_NAMES, LEARNERS

    results = outcome["results"]
    names = ("trained", *POLICIES)
    lines = [
        "# Tutor on the PRM800K level-1 MDPs",
        "",
        f"Local policy-gradient tutor, {outcome['episodes']} training episodes on the train "
        f"MDPs, seed {outcome['seed']}. Costs: env.HAND_OVER_COSTS {HAND_OVER_COSTS}. "
        "Mean utility per episode (one episode = one problem). Transfer gain is a "
        "synthetic mastery-model estimate, not measured student transfer performance.",
        "",
        "Public baselines use only executed history and legal actions. `trained`, "
        "`ask_on_load_bearing`, and `gold_group_history` receive supplied gold skill or "
        "importance labels: these are same-information comparisons for the numeric "
        "controller, but extra-information references for a text-only tutor. "
        "`privileged_rule` additionally sees hidden mastery. Similar train/test scores "
        "alone do not establish absence of overfitting or mathematical generalization.",
    ]
    for split in ("test", "train"):
        lines += [
            "",
            f"## {split.capitalize()} MDPs",
            "",
            "| policy | " + " | ".join(LEARNERS) + " | mean |",
            "|---|" + "---:|" * (len(LEARNERS) + 1),
        ]
        for name in names:
            cells = [results[split, name, learner]["utility"] for learner in LEARNERS]
            row = " | ".join(f"{value:.2f}" for value in cells)
            lines.append(f"| {name} | {row} | {sum(cells) / len(cells):.2f} |")
    lines += [
        "",
        "## Trained tutor's ask rates (test)",
        "",
        "| learner | load-bearing | routine | asks | frustration |",
        "|---|---:|---:|---:|---:|",
    ]
    for learner in LEARNERS:
        row = results["test", "trained", learner]
        rate = lambda value: "n/a" if value is None else f"{value:.0%}"  # noqa: E731
        lines.append(
            f"| {learner} | {rate(row['ask_rate_load_bearing'])} | {rate(row['ask_rate_routine'])}"
            f" | {row['asks']:.1f} | {row['frustration']:.2f} |"
        )
    fair = (*PUBLIC_POLICIES, *GOLD_POLICIES)
    gaps = []
    for learner in LEARNERS:
        best = max(fair, key=lambda name: results["test", name, learner]["utility"])
        gap = (
            results["test", "trained", learner]["utility"]
            - results["test", best, learner]["utility"]
        )
        gaps.append(f"{learner}: {gap:+.2f} vs {best}")
    lines += [
        "",
        "## Numeric tutor minus best rule without hidden mastery (test)",
        "",
        "; ".join(gaps) + ". These comparisons include gold-label rules.",
    ]
    lines += ["", "## Learned weights (ASK minus PLAY logit per feature)", ""]
    weights = outcome["weights"]
    lines += [
        f"- {name}: {weights['ASK'][i] - weights['PLAY'][i]:+.2f}"
        for i, name in enumerate(FEATURE_NAMES)
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pick = commands.add_parser("select", help="pick the problems and write the labeling sheet")
    pick.add_argument("--sheet", type=Path, default=SHEET)
    label = commands.add_parser("apply", help="read load-bearing labels from the sheet")
    label.add_argument("sheet", type=Path)
    train = commands.add_parser("run", help="train on the train MDPs, score on both splits")
    train.add_argument("--episodes", type=int, default=9000)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--out", type=Path, default=Path("artifacts/education-mdps-report.md"))
    args = parser.parse_args()
    if args.command == "select":
        problems = select()
        save(problems)
        write_sheet(problems, args.sheet)
        for split, entries in problems.items():
            steps = sum(len(entry["steps"]) for entry in entries)
            print(f"Wrote {path(split)}: {len(entries)} problems, {steps} steps")
        print(f"Wrote {args.sheet}: mark load_bearing y or n on every row")
    elif args.command == "apply":
        unlabeled = apply_labels(args.sheet)
        print(f"Applied labels; {unlabeled} steps still unlabeled")
    else:
        text = report(run(args.episodes, args.seed))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
