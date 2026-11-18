"""Solution graph from one PRM800K solution, Lightman et al 2023 under the MIT license"""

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
