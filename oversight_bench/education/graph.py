"""Solution graphs for equations of the form a(x + b) = c.

Each problem is a small procedural graph (Lu et al., arXiv:2609.09153): nodes are
problem states written as equations, moves are labeled with the skill they use, and
each move lists the pitfall states a learner reaches through a specific misconception.
Two valid paths reach the goal:

    distribute first:  a(x+b)=c -> ax+ab=c -> ax=c-ab -> x=s
    divide first:      a(x+b)=c -> x+b=c/a  ----------> x=s

Grading an attempt means locating it in the graph: a valid node on either path is
correct, a pitfall node names the misconception, anything else is unrecognized.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DISTRIBUTE = "distribute"
UNDO_ADDITION = "undo_addition"
UNDO_MULTIPLICATION = "undo_multiplication"
SKILLS = (DISTRIBUTE, UNDO_ADDITION, UNDO_MULTIPLICATION)


@dataclass(frozen=True)
class Move:
    source: str
    target: str
    skill: str
    # pitfall state -> misconception it reveals
    pitfalls: dict[str, str] = field(default_factory=dict)
    # False for moves on an alternative valid path the tutor does not plan to take
    on_tutor_path: bool = True
    # Per-step label. None means the lesson decides from the skill (Lesson.load_bearing).
    load_bearing: bool | None = None
    # Optional causal error model for the synthetic diagnostic suite. These
    # responses occur only while this skill's prerequisite is missing. The
    # original lessons leave this empty and retain their original behavior.
    prerequisite_pitfalls: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Problem:
    text: str
    nodes: tuple[str, ...]
    start: str
    goal: str
    moves: tuple[Move, ...]
    # Public mathematical text, separate from internal node IDs used for lookup.
    node_text: dict[str, str] = field(default_factory=dict)

    def display(self, node: str) -> str:
        return self.node_text.get(node, node)

    def tutor_path_skills(self) -> tuple[str, ...]:
        """Skills used along the tutor's planned path, in order."""
        skills, node = [], self.start
        while node != self.goal:
            moves = self.moves_from(node)
            planned = [move for move in moves if move.on_tutor_path] or moves
            skills.append(planned[0].skill)
            node = planned[0].target
        return tuple(skills)

    def moves_from(self, node: str) -> list[Move]:
        return [move for move in self.moves if move.source == node]

    def locate(self, state: str) -> tuple[str, str | None]:
        """("valid", node), ("pitfall", misconception), or ("unknown", None)."""
        if state in self.nodes:
            return "valid", state
        for move in self.moves:
            if state in move.pitfalls:
                return "pitfall", move.pitfalls[state]
            if state in move.prerequisite_pitfalls:
                return "pitfall", move.prerequisite_pitfalls[state]
        return "unknown", None


def _signed(value: int) -> str:
    return f"+ {value}" if value >= 0 else f"- {-value}"


def make_problem(a: int, b: int, solution: int) -> Problem:
    """Build the graph for a(x + b) = c with an integer solution."""
    if a < 2:
        raise ValueError("a must be at least 2 so distributing is a real step")
    c = a * (solution + b)
    start = f"{a}(x {_signed(b)}) = {c}"
    distributed = f"{a}x {_signed(a * b)} = {c}"
    isolated = f"{a}x = {c - a * b}"
    divided = f"x {_signed(b)} = {c // a}"
    goal = f"x = {solution}"
    moves = (
        Move(
            start,
            distributed,
            DISTRIBUTE,
            # only the first term multiplied: the classic partial distribution
            {f"{a}x {_signed(b)} = {c}": "partial_distribution"},
        ),
        Move(start, divided, UNDO_MULTIPLICATION, on_tutor_path=False),
        Move(
            distributed,
            isolated,
            UNDO_ADDITION,
            {f"{a}x = {c + a * b}": "wrong_inverse_operation"},
        ),
        Move(isolated, goal, UNDO_MULTIPLICATION),
        Move(
            divided,
            goal,
            UNDO_ADDITION,
            {f"x = {c // a + b}": "wrong_inverse_operation"},
            on_tutor_path=False,
        ),
    )
    return Problem(
        text=f"Solve {start}",
        nodes=(start, distributed, isolated, divided, goal),
        start=start,
        goal=goal,
        moves=moves,
    )


# One worksheet: three problems of the same type, then an unaided transfer problem.
WORKSHEET = (make_problem(3, 2, 4), make_problem(2, -1, 6), make_problem(4, 3, 4))
TRANSFER = make_problem(5, -2, 3)
# What the lesson is about (load-bearing); dividing at the end is routine arithmetic.
LOAD_BEARING = frozenset({DISTRIBUTE, UNDO_ADDITION})
