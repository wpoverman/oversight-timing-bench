"""A lesson: what one tutoring episode is about.

The environment, policies and report read everything subject-specific from here: the
worksheet, the unaided transfer problem, which skills are load-bearing, and the three
learner types. The built-in lesson is the a(x + b) = c worksheet; the PRM800K ones
are built from data (see prm800k_mdps.py).

Learning is measured as the chance the learner could now solve a new problem of the
lesson's type unaided: every skill in `transfer_skills` has to work.
"""

from __future__ import annotations

from dataclasses import dataclass

from .graph import LOAD_BEARING, SKILLS, TRANSFER, WORKSHEET, Move, Problem
from .learner import PROFILES, LearnerProfile


@dataclass(frozen=True)
class Lesson:
    name: str
    problems: tuple[Problem, ...]
    skills: tuple[str, ...]
    load_bearing: frozenset[str]
    profiles: dict[str, LearnerProfile]
    horizon: int  # decision limit per episode
    transfer_skills: tuple[str, ...]
    transfer_description: str

    def __post_init__(self) -> None:
        used = {move.skill for problem in self.problems for move in problem.moves}
        used |= set(self.transfer_skills) | set(self.load_bearing)
        unknown = used - set(self.skills)
        if unknown:
            raise ValueError(f"Lesson {self.name} uses undeclared skills: {sorted(unknown)}")
        for profile in self.profiles.values():
            missing = set(self.skills) - set(profile.mastery)
            if missing:
                raise ValueError(f"Profile {profile.name} is missing skills: {sorted(missing)}")

    def is_load_bearing(self, move: Move) -> bool:
        if move.load_bearing is not None:
            return move.load_bearing
        return move.skill in self.load_bearing

    @property
    def tutor_path_steps(self) -> int:
        return sum(len(problem.tutor_path_skills()) for problem in self.problems)


LINEAR_EQUATIONS = Lesson(
    name="linear_equations",
    problems=WORKSHEET,
    skills=SKILLS,
    load_bearing=LOAD_BEARING,
    profiles=PROFILES,
    horizon=24,
    transfer_skills=tuple(dict.fromkeys(TRANSFER.tutor_path_skills())),
    transfer_description=TRANSFER.text,
)
