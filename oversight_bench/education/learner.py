"""Simulated learner whose private mastery grows with practice and worked examples"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

from .graph import DISTRIBUTE, UNDO_ADDITION, UNDO_MULTIPLICATION, Move

GUESS = 0.05  # chance of a correct attempt on a skill whose prerequisite is missing


@dataclass(frozen=True)
class LearnerProfile:
    name: str
    mastery: dict[str, float]
    # skills whose prerequisite the learner lacks so attempts almost always fail
    missing_prerequisite: frozenset[str] = frozenset()
    practice_gain: float = 0.35
    feedback_gain: float = 0.05
    watch_gain: float = 0.05
    worked_example_gain: float = 0.2  # watching, when the prerequisite is missing
    alternative_path: float = 0.3  # chance of taking a valid path the tutor did not plan


PROFILES = {
    # has the prerequisites but not the lesson's skills
    "ready": LearnerProfile(
        "ready", {DISTRIBUTE: 0.45, UNDO_ADDITION: 0.55, UNDO_MULTIPLICATION: 0.95}
    ),
    # looks the same from outside but cannot distribute yet so worked examples teach
    "missing_prereq": LearnerProfile(
        "missing_prereq",
        {DISTRIBUTE: 0.05, UNDO_ADDITION: 0.55, UNDO_MULTIPLICATION: 0.95},
        missing_prerequisite=frozenset({DISTRIBUTE}),
    ),
    # practice adds almost nothing so asking mostly costs time
    "mastered": LearnerProfile(
        "mastered", {DISTRIBUTE: 0.97, UNDO_ADDITION: 0.97, UNDO_MULTIPLICATION: 0.98}
    ),
}


@dataclass
class Learner:
    profile: LearnerProfile
    mastery: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.mastery:
            self.mastery = dict(self.profile.mastery)

    def p_correct(self, skill: str) -> float:
        if skill in self.profile.missing_prerequisite:
            return GUESS
        return self.mastery[skill]

    def choose_move(self, moves: list[Move], rng: random.Random) -> Move:
        """Valid move to try when the path forks"""
        if len(moves) == 1:
            return moves[0]
        alternative = [move for move in moves if not move.on_tutor_path]
        planned = [move for move in moves if move.on_tutor_path]
        if alternative and planned and rng.random() < self.profile.alternative_path:
            return alternative[0]
        return planned[0] if planned else moves[0]

    def attempt(self, move: Move, rng: random.Random) -> tuple[bool, str]:
        """Attempt a move and update mastery"""
        correct = rng.random() < self.p_correct(move.skill)
        if correct:
            self._learn(move.skill, self.profile.practice_gain)
            return True, move.target
        self._learn(move.skill, self.profile.feedback_gain)
        pitfalls = move.pitfalls
        if move.skill in self.profile.missing_prerequisite and move.prerequisite_pitfalls:
            pitfalls = move.prerequisite_pitfalls
        if len(pitfalls) == 1:
            return False, next(iter(pitfalls))
        if pitfalls:
            return False, rng.choice(sorted(pitfalls))
        return False, "unrecognized"

    def watch(self, move: Move) -> None:
        """Learner watches the tutor do the step"""
        if move.skill in self.profile.missing_prerequisite:
            self._learn_prerequisite(move.skill)
        else:
            self._learn(move.skill, self.profile.watch_gain)

    def transfer_probability(self, skills: tuple[str, ...]) -> float:
        """Chance of solving a transfer problem unaided"""
        probability = 1.0
        for skill in skills:
            probability *= self.p_correct(skill)
        return probability

    def _learn(self, skill: str, rate: float) -> None:
        if skill in self.profile.missing_prerequisite:
            return
        self.mastery[skill] += rate * (1.0 - self.mastery[skill])

    def _learn_prerequisite(self, skill: str) -> None:
        # enough worked examples fill in the prerequisite
        self.mastery[skill] += self.profile.worked_example_gain * (1.0 - self.mastery[skill])
        if self.mastery[skill] >= 0.3:
            self.profile = replace(
                self.profile, missing_prerequisite=self.profile.missing_prerequisite - {skill}
            )


def standard_profiles(
    skills: tuple[str, ...], load_bearing: frozenset[str], missing: str
) -> dict[str, LearnerProfile]:
    """The same three learner types for any lesson"""
    if missing not in load_bearing:
        raise ValueError("The missing prerequisite should be a load-bearing skill")

    def start(skill: str, learning: float) -> float:
        return learning if skill in load_bearing else 0.95

    return {
        "ready": LearnerProfile("ready", {skill: start(skill, 0.5) for skill in skills}),
        "missing_prereq": LearnerProfile(
            "missing_prereq",
            {skill: 0.05 if skill == missing else start(skill, 0.5) for skill in skills},
            missing_prerequisite=frozenset({missing}),
        ),
        "mastered": LearnerProfile("mastered", {skill: 0.97 for skill in skills}),
    }
