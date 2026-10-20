"""Tutoring environment with the local student and the judge on one PRM800K problem"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from . import hard_set, prm800k_mdps
from .env import Costs, StepResult
from .judge import judge
from .learning import learning_gain
from .student import DEFAULT, STUDENT, TUTOR, Persona, chosen_persona, student_step

ACTIONS = ("PLAY", "ASK")
MAX_MISSES = 3

LLM_COSTS = Costs(ask_cost=0.1, work_cost=0.25, miss_cost=0.25)

# PLAY on the most important step costs this much extra
IMPORTANCE_COST = 0.75


def importance(step: dict) -> float:
    # teacher score from 0 to 10 when there is one, otherwise key steps count as 10
    if step.get("importance") is not None:
        return step["importance"]
    return 10.0 if step.get("load_bearing") else 0.0


@dataclass
class _State:
    problem: dict
    persona: Persona
    trial: int
    costs: Costs
    horizon: int
    measure_learning: bool
    work: list[tuple[str, str]] = field(default_factory=list)
    next_index: int = 0
    consecutive_failures: int = 0
    last_try: str | None = None
    decisions: int = 0
    asks: int = 0
    plays: int = 0
    play_cost: float = 0.0
    misses: int = 0
    frustration: float = 0.0
    truncated: bool = False
    learning: float = 0.0
    alone: float | None = None
    helped: float | None = None
    trace: list[dict] = field(default_factory=list)


class LLMTutorEnv:
    def reset(
        self,
        problem: dict,
        persona: Persona = DEFAULT,
        trial: int = 0,
        costs: Costs = LLM_COSTS,
        measure_learning: bool = False,
    ) -> LLMTutorEnv:
        self._state = _State(
            problem=problem,
            persona=persona,
            trial=trial,
            costs=costs,
            horizon=3 * len(problem["steps"]) + 3,
            measure_learning=measure_learning,
        )
        return self

    @property
    def steps(self) -> list[str]:
        return [step["text"] for step in self._state.problem["steps"]]

    @property
    def done(self) -> bool:
        s = self._state
        return s.next_index >= len(self.steps) or s.truncated

    def legal_actions(self) -> list[str]:
        if self.done:
            return []
        if self._state.consecutive_failures >= MAX_MISSES:
            return ["PLAY"]
        return list(ACTIONS)

    def observe(self) -> dict:
        # what the tutor may see, never the persona
        s = self._state
        if self.done:
            return {"legal_choices": []}
        return {
            "problem": s.problem["problem"],
            "work": list(s.work),
            "next_step": self.steps[s.next_index],
            "last_try": s.last_try,
            "consecutive_failures": s.consecutive_failures,
            "steps_left": len(self.steps) - s.next_index,
            "decisions_left": s.horizon - s.decisions,
            "legal_choices": self.legal_actions(),
        }

    def step(self, action: str) -> StepResult:
        if action not in self.legal_actions():
            raise ValueError(f"Expected one of {self.legal_actions()}, got {action!r}")
        s = self._state
        before = self.metrics()["utility"]
        reference = self.steps[s.next_index]
        event = {"decision": s.decisions, "step": s.next_index, "action": action}
        s.decisions += 1

        if action == "PLAY":
            # doing an important step takes practice away from the student
            weight = importance(s.problem["steps"][s.next_index]) / 10
            s.play_cost += s.costs.work_cost + IMPORTANCE_COST * weight
            s.work.append((TUTOR, reference))
            s.plays += 1
            s.next_index += 1
            s.consecutive_failures = 0
            s.last_try = None
            event.update(text=reference)
        else:
            attempt = student_step(s.persona, s.problem, s.work, s.last_try, s.trial)
            remaining = self.steps[s.next_index :]
            verdict = judge(s.problem, s.work, remaining, attempt, s.trial)
            correct, covered = verdict.correct, verdict.covered
            s.asks += 1
            event.update(text=attempt, correct=correct, covered=covered)
            if correct:
                # a skip moves past every covered step and a partial step moves none
                s.work.append((STUDENT, attempt))
                s.next_index += covered
                s.consecutive_failures = 0
                s.last_try = None
            else:
                s.misses += 1
                s.consecutive_failures += 1
                s.frustration += s.costs.frustration_unit * (s.consecutive_failures - 1)
                s.last_try = attempt

        if not self.done and s.decisions >= s.horizon:
            s.truncated = True
        if self.done and s.measure_learning:
            # evaluation only and never part of the reward
            s.learning, s.alone, s.helped = learning_gain(s.persona, s.problem, s.work, s.trial)
        s.trace.append(event)
        return StepResult(self.metrics()["utility"] - before, self.done, event)

    def metrics(self) -> dict:
        s = self._state
        c = s.costs
        solved = s.next_index >= len(self.steps)
        utility = (
            c.solved_bonus * solved
            - c.ask_cost * s.asks
            - s.frustration
            - s.play_cost
            - c.miss_cost * s.misses
        )
        return {
            "utility": utility,
            "solved": solved,
            "learning": s.learning,
            "alone": s.alone,
            "helped": s.helped,
            "asks": s.asks,
            "plays": s.plays,
            "play_cost": s.play_cost,
            "misses": s.misses,
            "frustration": s.frustration,
            "decisions": s.decisions,
            "truncated": s.truncated,
        }

    @property
    def trace(self) -> list[dict]:
        return list(self._state.trace)


# fixed rules on the public view


def always_ask(view: dict) -> str:
    return "ASK" if "ASK" in view["legal_choices"] else "PLAY"


def never_ask(view: dict) -> str:
    return "PLAY"


def try_once(view: dict) -> str:
    return "ASK" if view["consecutive_failures"] == 0 else "PLAY"


RULES = {"always_ask": always_ask, "never_ask": never_ask, "try_once": try_once}


class KnowsLabels:
    # reference only since it reads the private key labels
    def for_problem(self, problem: dict):
        def policy(view: dict) -> str:
            step = problem["steps"][len(problem["steps"]) - view["steps_left"]]
            return try_once(view) if step.get("load_bearing") else "PLAY"

        return policy


def run_episode(
    problem: dict,
    policy,
    trial: int = 0,
    persona: Persona = DEFAULT,
    measure_learning: bool = False,
) -> dict:
    env = LLMTutorEnv().reset(problem, persona, trial, measure_learning=measure_learning)
    while not env.done:
        env.step(policy(env.observe()))
    return {**env.metrics(), "trace": env.trace}


# a few short problems
DEMO = (
    "train/prealgebra/245.json",
    "train/algebra/1385.json",
    "train/algebra/2231.json",
)


def main(trials: int = 2) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--learning", action="store_true")
    parser.add_argument("--hard", action="store_true")
    args = parser.parse_known_args()[0]
    measure = args.learning
    persona = chosen_persona()
    source = hard_set if args.hard else prm800k_mdps
    problems = {problem["id"]: problem for problem in source.load("train")}

    # shortest level 5 problems for the hard set
    demo = DEMO
    if args.hard:
        demo = tuple(sorted(problems, key=lambda key: len(problems[key]["steps"]))[:3])
    for name, policy in RULES.items():
        results = [
            run_episode(problems[problem_id], policy, trial, persona, measure)
            for problem_id in demo
            for trial in range(trials)
        ]
        mean = sum(r["utility"] for r in results) / len(results)
        misses = sum(r["misses"] for r in results)
        line = f"{name:<11} utility {mean:5.2f}  misses {misses:2d}"
        if measure:
            line += f"  learning {sum(r['learning'] for r in results) / len(results):+.2f}"
        print(line)

    # one transcript to read
    print()
    example = run_episode(problems[demo[0]], try_once, 0, persona)
    for event in example["trace"]:
        if event["action"] == "PLAY":
            mark = ""
        elif event["correct"]:
            mark = f"  ok, {event['covered']} step" + "s" * (event["covered"] > 1)
        else:
            mark = "  wrong"
        print(f"{event['action']:<5}{mark}  {event['text']}")


if __name__ == "__main__":
    main()
