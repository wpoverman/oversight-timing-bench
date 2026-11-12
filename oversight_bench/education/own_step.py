"""Reply format and update for a tutor that writes the step it may show"""

from __future__ import annotations

import argparse
import re

from ..tinker_loop import InvalidModelReply, policy_gradient_inputs

STEP_THEN_CHOICE = (
    "Reply in two parts. Start with STEP: and write the next step of the solution the way "
    "you would show it to the student. Then end with a last line that is CHOICE: and one "
    "word, ASK or PLAY. The student sees your step only on PLAY, and a step with a mistake "
    "is not shown."
)

REPLY = re.compile(r"STEP:\s*(\S.*?)\s*\nCHOICE:\s*(PLAY|ASK)[.!?]?", re.DOTALL)
MARK = "CHOICE:"

# room for one written step
STEP_TOKENS = 200

# joint gives the whole reply one advantage, factored gives the step and the choice their own
UPDATES = ("joint", "factored")


def chosen_own_step() -> bool:
    parser = argparse.ArgumentParser()
    parser.add_argument("--own-step", action="store_true", help="the tutor writes the step")
    return parser.parse_known_args()[0].own_step


def chosen_update() -> str:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", choices=UPDATES, default="joint")
    return parser.parse_known_args()[0].update


def parse_reply(text: str, legal: list[str], *, stop_reason: str | None = None) -> tuple[str, str]:
    # the choice and the step, or an invalid reply when either part is missing or cut off
    match = REPLY.fullmatch(text.strip())
    if (
        match is None
        or match.group(2) not in legal
        or (stop_reason is not None and stop_reason != "stop")
    ):
        raise InvalidModelReply(text, legal, stop_reason)
    return match.group(2), match.group(1)


def choice_start(tokenizer, tokens: list[int]) -> int:
    # first token after the CHOICE mark, where the step ends and the choice begins
    for end in range(1, len(tokens) + 1):
        if MARK in tokenizer.decode(list(tokens[:end]), skip_special_tokens=True):
            return end
    return len(tokens)


def factored_datum(prompt, tokens, logprobs, split: int, step: float, choice: float):
    # step tokens and choice tokens each carry their own advantage
    import tinker

    inputs = policy_gradient_inputs(prompt, tokens, logprobs, 0.0)
    sampled = [float(step)] * split + [float(choice)] * (len(tokens) - split)
    inputs["advantages"][-len(tokens) :] = sampled
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(inputs["model_tokens"]),
        loss_fn_inputs={
            "target_tokens": inputs["target_tokens"],
            "logprobs": inputs["logprobs"],
            "advantages": inputs["advantages"],
        },
    )
