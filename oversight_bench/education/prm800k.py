"""Turn one PRM800K solution into a solution graph (Lightman et al., 2023; MIT license).

PRM800K has step-by-step solutions to MATH problems. At each step, human graders
rated several model-written candidates as good (+1), neutral (0) or wrong (-1), and
the solution continues along the chosen candidate (or a grader's own step). That maps
onto a solution graph:

- the accepted path becomes the tutor's path, one move per step,
- the candidates rated wrong at a step become that move's pitfalls (what a learner's
  miss looks like),
- neutral and alternative good candidates are dropped, since PRM800K does not continue
  them, so each problem has a single path.

PRM800K has no skill or importance labels. Each step carries its own `skill` and
`load_bearing` label (see prm800k_mdps.py).
"""

from __future__ import annotations

from .graph import Move, Problem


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
        text=entry["problem"],
        nodes=tuple(nodes),
        start=nodes[0],
        goal=nodes[-1],
        moves=moves,
        node_text=dict(zip(nodes, [entry["problem"], *(s["text"] for s in entry["steps"])])),
    )
