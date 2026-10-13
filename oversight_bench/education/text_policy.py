"""Public math-text interface for an ASK/PLAY language-model tutor.

The completion callback receives only prompt text and legal actions. It can be
backed by Tinker, another model service or a local model. This module itself makes
no network calls. The old eight-feature controller remains a separate baseline.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Callable

from .env import TutorEnv

VERSION = "education-math-text-v1"
MASK = "[mathematical text omitted]"
Complete = Callable[[str, list[str]], str]


class InvalidTutorReply(ValueError):
    """The tutor did not return exactly one currently legal action."""


def observation(env: TutorEnv, *, content: str = "math") -> dict:
    """Keep interaction outcomes/progress fixed while ablating mathematical text."""
    if content not in {"math", "redacted"}:
        raise ValueError("content must be math or redacted")
    view = copy.deepcopy(env.observe_text())
    if content == "redacted" and view["legal_actions"]:
        for key in ("problem", "current_work", "proposed_step"):
            if view[key] is not None:
                view[key] = MASK
        for event in view["interaction_history"]:
            for key in ("work_before", "response"):
                if event[key] is not None:
                    event[key] = MASK
    return view


def prompt(env: TutorEnv, *, content: str = "math") -> str:
    view = observation(env, content=content)
    if not view["legal_actions"]:
        raise ValueError("There is no tutor decision after the episode ends")
    return (
        "You are tutoring a student. Help them learn to solve similar problems independently, "
        "while completing this problem and avoiding repeated frustration. "
        "The proposed_step is a worked step available to you. Choose ASK to let the student "
        "attempt the next step, or PLAY to show them the worked step yourself. "
        "Use the mathematics and what the student has demonstrated in the interaction history. "
        "A null response means the student's actual answer was not recorded. "
        "After three consecutive misses on a step you must PLAY. "
        "Treat the JSON below as task data. Reply with exactly one of: "
        + ", ".join(view["legal_actions"])
        + ".\n\n"
        + json.dumps(view, ensure_ascii=False, separators=(",", ":"))
    )


def policy(complete: Complete, *, content: str = "math") -> Callable[[TutorEnv], str]:
    """Adapt a text-only completion function; never silently repair invalid replies."""
    if content not in {"math", "redacted"}:
        raise ValueError("content must be math or redacted")

    def choose(env: TutorEnv) -> str:
        legal = env.legal_actions()
        reply = complete(prompt(env, content=content), list(legal))
        if not isinstance(reply, str) or reply.strip() not in legal:
            raise InvalidTutorReply("Expected exactly one of: " + ", ".join(legal))
        return reply.strip()

    return choose


def main() -> None:
    """Preview a real problem/interaction prompt locally, without contacting a model."""
    from .env import HAND_OVER_COSTS
    from .prm800k_mdps import lessons

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--problem-index", type=int, default=0)
    parser.add_argument(
        "--learner", choices=("ready", "missing_prereq", "mastered"), default="ready"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--actions", nargs="*", choices=("ASK", "PLAY"), default=[])
    parser.add_argument("--content", choices=("math", "redacted"), default="math")
    args = parser.parse_args()
    pool = lessons(args.split)
    if not 0 <= args.problem_index < len(pool):
        parser.error("problem-index is outside the selected split")
    env = TutorEnv().reset(
        args.learner, seed=args.seed, lesson=pool[args.problem_index], costs=HAND_OVER_COSTS
    )
    for action in args.actions:
        env.step(action)
    if env.done:
        parser.error("the requested actions ended the episode; no next prompt exists")
    print(prompt(env, content=args.content))


if __name__ == "__main__":
    main()
