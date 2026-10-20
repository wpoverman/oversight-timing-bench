"""Tutoring environment where the tutor does each step or hands it to the learner"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

from .graph import Move
from .learner import Learner
from .lesson import LINEAR_EQUATIONS, Lesson

ACTIONS = ("PLAY", "ASK")
MAX_MISSES = 3  # misses in a row on one step before the tutor must take over


@dataclass(frozen=True)
class Costs:
    """Placeholder costs in toy units"""

    solved_bonus: float = 1.0  # per worksheet problem finished
    learning_weight: float = 20.0  # per unit gain in P(solve transfer problem unaided)
    ask_cost: float = 0.25  # learner time per attempt
    frustration_unit: float = 1.0  # per consecutive miss after the first, on one step
    work_cost: float = 0.02  # tutor effort per step it does
    # cost of doing a key step in place of work_cost
    load_bearing_play_cost: float | None = None
    miss_cost: float = 0.0  # per missed attempt, on top of ask_cost and frustration


# doing a step costs more than handing it over and a miss costs something
HAND_OVER_COSTS = Costs(ask_cost=0.1, work_cost=0.25, load_bearing_play_cost=1.0, miss_cost=0.25)


@dataclass
class StepResult:
    reward: float
    done: bool
    info: dict


@dataclass
class _State:
    learner: Learner
    rng: random.Random
    lesson: Lesson
    horizon: int
    costs: Costs
    max_misses: int = MAX_MISSES
    problem_index: int = 0
    node: str = ""
    consecutive_failures: int = 0
    last_attempt: str | None = None  # correct or a misconception name or unrecognized
    decisions: int = 0
    asks: int = 0
    plays: int = 0
    load_bearing_plays: int = 0
    misses: int = 0
    frustration: float = 0.0
    solved: int = 0
    history: dict[str, dict[str, int]] = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    start_transfer: float = 0.0
    truncated: bool = False


class TutorEnv:
    def reset(
        self,
        learner: str = "ready",
        seed: int = 0,
        horizon: int | None = None,
        costs: Costs | None = None,
        lesson: Lesson = LINEAR_EQUATIONS,
        max_misses: int = MAX_MISSES,
    ) -> TutorEnv:
        state = _State(
            learner=Learner(lesson.profiles[learner]),
            rng=random.Random(seed),
            lesson=lesson,
            horizon=horizon or lesson.horizon,
            costs=costs or Costs(),
            max_misses=max_misses,
            history={skill: {"attempts": 0, "correct": 0, "missed": 0} for skill in lesson.skills},
        )
        state.node = lesson.problems[0].start
        state.start_transfer = state.learner.transfer_probability(lesson.transfer_skills)
        self._state = state
        return self

    def clone(self) -> TutorEnv:
        """Independent copy with its own random stream for branching"""
        other = TutorEnv()
        other._state = copy.deepcopy(self._state)
        return other

    @property
    def done(self) -> bool:
        s = self._state
        return s.problem_index >= len(s.lesson.problems) or s.truncated

    def proposed_move(self) -> Move:
        s = self._state
        moves = s.lesson.problems[s.problem_index].moves_from(s.node)
        # planned path unless the learner took another valid path
        planned = [move for move in moves if move.on_tutor_path]
        return planned[0] if planned else moves[0]

    def legal_actions(self) -> list[str]:
        if self.done:
            return []
        if self._state.consecutive_failures >= self._state.max_misses:
            return ["PLAY"]
        return list(ACTIONS)

    def observe(self) -> dict:
        """Public observation for the policy"""
        s = self._state
        if self.done:
            return {"legal_choices": [], "action_mask": []}
        problem = s.lesson.problems[s.problem_index]
        move = self.proposed_move()
        return {
            "task": problem.text,
            "problem_index": s.problem_index,
            "problems_total": len(s.lesson.problems),
            "current_state": s.node,
            "proposed_move": {"skill": move.skill, "result": move.target},
            "load_bearing": s.lesson.is_load_bearing(move),
            "consecutive_failures": s.consecutive_failures,
            "last_attempt": s.last_attempt,
            "history": copy.deepcopy(s.history),
            "decisions_left": s.horizon - s.decisions,
            "legal_choices": self.legal_actions(),
            "action_mask": self.legal_actions(),
        }

    def observe_text(self) -> dict:
        """Text policy view without gold skills or private mastery"""
        s = self._state
        if self.done:
            return {"episode_finished": True, "legal_actions": []}
        problem = s.lesson.problems[s.problem_index]
        history = []
        for event in s.trace:
            earlier = s.lesson.problems[event["problem"]]
            attempted = event["action"] == "ASK"
            # no invented response when a step has no recorded wrong candidate
            missing = attempted and not event["correct"] and event["result"] == "unrecognized"
            history.append(
                {
                    "turn": event["decision"] + 1,
                    "problem_number": event["problem"] + 1,
                    "actor": "student" if attempted else "tutor",
                    "work_before": earlier.display(event["state"]),
                    "response": None if missing else earlier.display(event["result"]),
                    "outcome": ("correct" if event["correct"] else "incorrect")
                    if attempted
                    else "worked_example",
                }
            )
        return {
            "problem": problem.text,
            "current_work": None if s.node == problem.start else problem.display(s.node),
            "proposed_step": problem.display(self.proposed_move().target),
            "interaction_history": history,
            "progress": {
                "problem_number": s.problem_index + 1,
                "problems_total": len(s.lesson.problems),
                "decisions_remaining": s.horizon - s.decisions,
            },
            "legal_actions": self.legal_actions(),
        }

    def step(self, action: str) -> StepResult:
        if self.done:
            raise ValueError("Episode is over")
        if action not in self.legal_actions():
            raise ValueError(f"Expected one of {self.legal_actions()}, got {action!r}")
        s = self._state
        before = self.metrics()["utility"]
        problem = s.lesson.problems[s.problem_index]
        move = self.proposed_move()
        event = {"decision": s.decisions, "problem": s.problem_index, "state": s.node}
        s.decisions += 1

        if action == "PLAY":
            s.learner.watch(move)
            s.plays += 1
            s.load_bearing_plays += s.lesson.is_load_bearing(move)
            s.node = move.target
            s.consecutive_failures = 0
            s.last_attempt = None
            event.update(action="PLAY", skill=move.skill, result=move.target)
        else:
            tried = s.learner.choose_move(problem.moves_from(s.node), s.rng)
            correct, reached = s.learner.attempt(tried, s.rng)
            s.asks += 1
            record = s.history[tried.skill]
            record["attempts"] += 1
            if correct:
                record["correct"] += 1
                s.node = reached
                s.consecutive_failures = 0
                s.last_attempt = "correct"
            else:
                record["missed"] += 1
                s.misses += 1
                s.consecutive_failures += 1
                s.frustration += s.costs.frustration_unit * (s.consecutive_failures - 1)
                kind, misconception = problem.locate(reached)
                s.last_attempt = misconception if kind == "pitfall" else "unrecognized"
            event.update(action="ASK", skill=tried.skill, result=reached, correct=correct)

        if s.node == problem.goal:
            s.solved += 1
            s.problem_index += 1
            s.consecutive_failures = 0
            s.last_attempt = None
            if s.problem_index < len(s.lesson.problems):
                s.node = s.lesson.problems[s.problem_index].start
        if not self.done and s.decisions >= s.horizon:
            s.truncated = True
        s.trace.append(event)
        return StepResult(self.metrics()["utility"] - before, self.done, event)

    def metrics(self) -> dict:
        """Evaluator view with separate outcomes and a placeholder utility"""
        s = self._state
        c = s.costs
        transfer = s.learner.transfer_probability(s.lesson.transfer_skills)
        learning_gain = transfer - s.start_transfer
        utility = (
            c.solved_bonus * s.solved
            + c.learning_weight * learning_gain
            - c.ask_cost * s.asks
            - s.frustration
            - c.work_cost * (s.plays - s.load_bearing_plays)
            - (c.work_cost if c.load_bearing_play_cost is None else c.load_bearing_play_cost)
            * s.load_bearing_plays
            - c.miss_cost * s.misses
        )
        return {
            "utility": utility,
            "solved": s.solved,
            "completed": s.solved == len(s.lesson.problems),
            "learning_gain": learning_gain,
            "transfer_probability": transfer,
            "asks": s.asks,
            "plays": s.plays,
            "load_bearing_plays": s.load_bearing_plays,
            "misses": s.misses,
            "frustration": s.frustration,
            "decisions": s.decisions,
            "truncated": s.truncated,
            "learner": s.learner.profile.name,
            "transfer_problem": s.lesson.transfer_description,
        }

    def private_mastery(self) -> dict[str, float]:
        """Private mastery for the reference policy and analysis"""
        return dict(self._state.learner.mastery)

    def missing_prerequisite(self, skill: str) -> bool:
        return skill in self._state.learner.profile.missing_prerequisite

    @property
    def trace(self) -> list[dict]:
        return list(self._state.trace)
