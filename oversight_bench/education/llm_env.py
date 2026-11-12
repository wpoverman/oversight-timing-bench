"""Tutoring environment with the local student and the judge on one PRM800K problem"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from . import hard_set, prm800k_mdps
from .env import StepResult
from .judge import judge
from .learning import learning_gain
from .student import DEFAULT, STUDENT, TUTOR, Persona, chosen_persona, student_step

ACTIONS = ("PLAY", "ASK")
MAX_MISSES = 3


@dataclass(frozen=True)
class Scoring:
    # costs on a routine step and on a key step with teacher scores in between
    ask: tuple[float, float]
    play: tuple[float, float]
    miss: float = 0.25
    frustration_unit: float = 1.0
    solved_bonus: float = 1.0

    def ask_cost(self, weight: float) -> float:
        return self.ask[0] + (self.ask[1] - self.ask[0]) * weight

    def play_cost(self, weight: float) -> float:
        return self.play[0] + (self.play[1] - self.play[0]) * weight


# play is expected on routine steps and ask on key steps
LABELED = Scoring(ask=(0.25, 0.0), play=(0.0, 1.0))

# the earlier flat ask cost with extra cost for playing a key step
FLAT = Scoring(ask=(0.1, 0.1), play=(0.25, 1.0))

SCORINGS = {"labeled": LABELED, "flat": FLAT}


def chosen_scoring() -> Scoring:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scoring", choices=sorted(SCORINGS), default="labeled")
    return SCORINGS[parser.parse_known_args()[0].scoring]


# what training maximizes, every report shows all four
REWARDS = ("utility", "utility_key", "tutor", "utility_tutor", "utility_key_tutor")
MIX = 0.5


def chosen_reward() -> str:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward", choices=REWARDS, default="utility")
    return parser.parse_known_args()[0].reward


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
    scoring: Scoring
    reward: str
    horizon: int
    measure_learning: bool
    work: list[tuple[str, str]] = field(default_factory=list)
    next_index: int = 0
    consecutive_failures: int = 0
    last_try: str | None = None
    # a step the tutor wrote that the judge rejected while its step is still open
    last_show: str | None = None
    decisions: int = 0
    asks: int = 0
    ask_cost: float = 0.0
    plays: int = 0
    play_cost: float = 0.0
    # first choice on each step against the labels with misses left out
    decided: set[int] = field(default_factory=set)
    label_cost: float = 0.0
    # steps the student did including the ones a single answer covered
    student_steps: int = 0
    student_key_steps: int = 0
    misses: int = 0
    # steps the tutor wrote that the judge rejected
    rejected: int = 0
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
        scoring: Scoring | None = None,
        measure_learning: bool = False,
        reward: str | None = None,
    ) -> LLMTutorEnv:
        self._state = _State(
            problem=problem,
            persona=persona,
            trial=trial,
            scoring=scoring or chosen_scoring(),
            reward=reward or chosen_reward(),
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
            # teacher label, shown only to tutors run with labels
            "key_step": importance(s.problem["steps"][s.next_index]) > 0,
            "last_try": s.last_try,
            "last_show": s.last_show,
            "consecutive_failures": s.consecutive_failures,
            "steps_left": len(self.steps) - s.next_index,
            "decisions_left": s.horizon - s.decisions,
            "legal_choices": self.legal_actions(),
        }

    def step(self, action: str, text: str | None = None) -> StepResult:
        # text is a step the tutor wrote itself to show in place of the reference
        if action not in self.legal_actions():
            raise ValueError(f"Expected one of {self.legal_actions()}, got {action!r}")
        s = self._state
        before = self.metrics()["reward"]
        reference = self.steps[s.next_index]
        event = {"decision": s.decisions, "step": s.next_index, "action": action}
        s.decisions += 1
        weight = importance(s.problem["steps"][s.next_index]) / 10
        if s.next_index not in s.decided:
            s.decided.add(s.next_index)
            cost = LABELED.play_cost if action == "PLAY" else LABELED.ask_cost
            s.label_cost += cost(weight)

        if action == "PLAY" and text is not None:
            self._show(text, event)
        elif action == "PLAY":
            # doing an important step takes practice away from the student
            s.play_cost += s.scoring.play_cost(weight)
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
            # trying a routine step spends the student's time
            s.ask_cost += s.scoring.ask_cost(weight)
            event.update(text=attempt, correct=correct, covered=covered)
            if correct:
                # a skip moves past every covered step and a partial step moves none
                done = range(s.next_index, s.next_index + covered)
                # covered steps count as asked by the tutor and done by the student
                s.decided.update(done)
                s.student_steps += len(done)
                s.student_key_steps += sum(importance(s.problem["steps"][i]) > 0 for i in done)
                s.work.append((STUDENT, attempt))
                s.next_index += covered
                s.consecutive_failures = 0
                s.last_try = None
            else:
                s.misses += 1
                s.consecutive_failures += 1
                s.frustration += s.scoring.frustration_unit * (s.consecutive_failures - 1)
                s.last_try = attempt

        if s.next_index > event["step"]:
            s.last_show = None
        if not self.done and s.decisions >= s.horizon:
            s.truncated = True
        if self.done and s.measure_learning:
            # evaluation only and never part of the reward
            s.learning, s.alone, s.helped = learning_gain(s.persona, s.problem, s.work, s.trial)
        s.trace.append(event)
        return StepResult(self.metrics()["reward"] - before, self.done, event)

    def _show(self, text: str, event: dict) -> None:
        # a step the tutor wrote is shown only when the judge accepts it
        s = self._state
        verdict = judge(s.problem, s.work, self.steps[s.next_index :], text, s.trial)
        event.update(text=text, correct=verdict.correct, covered=verdict.covered)
        if not verdict.correct:
            # a wrong demonstration costs as much as a miss and leaves the step open
            s.rejected += 1
            s.last_show = text
            return
        done = range(s.next_index, s.next_index + verdict.covered)
        # showing pays for every reference step the shown step covers
        steps = s.problem["steps"]
        s.play_cost += sum(s.scoring.play_cost(importance(steps[i]) / 10) for i in done)
        s.decided.update(done)
        s.work.append((TUTOR, text))
        s.plays += 1
        if verdict.covered:
            s.next_index += verdict.covered
            s.consecutive_failures = 0
            s.last_try = None

    def metrics(self) -> dict:
        s = self._state
        c = s.scoring
        solved = s.next_index >= len(self.steps)
        costs = s.ask_cost + s.play_cost + c.miss * (s.misses + s.rejected) + s.frustration
        utility = c.solved_bonus * solved - costs
        tutor = 1.0 - s.label_cost
        # extra credit for the share of key steps the student did
        keys = sum(importance(step) > 0 for step in s.problem["steps"])
        utility_key = utility + c.solved_bonus * (s.student_key_steps / keys if keys else 0.0)
        scores = {
            "utility": utility,
            "utility_key": utility_key,
            "tutor": tutor,
            "utility_tutor": (1 - MIX) * utility + MIX * tutor,
            "utility_key_tutor": (1 - MIX) * utility_key + MIX * tutor,
        }
        return {
            **scores,
            "reward": scores[s.reward],
            "student_steps": s.student_steps,
            "student_key_steps": s.student_key_steps,
            "solved": solved,
            "learning": s.learning,
            "alone": s.alone,
            "helped": s.helped,
            "asks": s.asks,
            "plays": s.plays,
            "play_cost": s.play_cost,
            "misses": s.misses,
            "rejected": s.rejected,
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


def act(env, choice) -> StepResult:
    # a tutor that writes its own step returns it with the choice
    return env.step(*choice) if isinstance(choice, tuple) else env.step(choice)


def run_episode(
    problem: dict,
    policy,
    trial: int = 0,
    persona: Persona = DEFAULT,
    measure_learning: bool = False,
) -> dict:
    env = LLMTutorEnv().reset(problem, persona, trial, measure_learning=measure_learning)
    while not env.done:
        act(env, policy(env.observe()))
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
