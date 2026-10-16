"""OpenAI chat calls shared by the student and the judge"""

from __future__ import annotations

from functools import cache


@cache
def _client():
    from openai import OpenAI

    return OpenAI()


def ask(messages: list[dict], model: str, temperature: float, trial: int, max_tokens: int) -> str:
    response = _client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=trial,
    )
    return response.choices[0].message.content.strip()