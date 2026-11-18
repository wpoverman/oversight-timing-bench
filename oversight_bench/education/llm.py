"""Chat calls for the student and the judge, cached on disk"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from functools import cache
from pathlib import Path

CACHE = Path(".llm_cache")
OLLAMA = "http://localhost:11434/api/chat"
OPENAI, LOCAL = "openai", "ollama"

# reasoning models think before they answer so they get room beyond the visible reply
THINKING_ROOM = 16000

# OpenAI reasoning models take no temperature and count thinking in their token limit
REASONING = re.compile(r"^(o\d|gpt-[5-9])")


@cache
def _client():
    from openai import OpenAI

    return OpenAI()


def _openai(
    messages: list[dict], model: str, temperature: float, trial: int, max_tokens: int
) -> str:
    if REASONING.match(model):
        limits = {"max_completion_tokens": max_tokens + THINKING_ROOM}
    else:
        limits = {"temperature": temperature, "max_tokens": max_tokens}
    response = _client().chat.completions.create(
        model=model, messages=messages, seed=trial, **limits
    )
    choice = response.choices[0]
    if getattr(choice, "finish_reason", None) not in (None, "stop"):
        raise RuntimeError("Chat generation did not finish normally")
    if getattr(choice.message, "refusal", None):
        raise RuntimeError("Chat generation was refused")
    return choice.message.content or ""


def _post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())


def _ollama(
    messages: list[dict], model: str, temperature: float, trial: int, max_tokens: int
) -> str:
    options = {"temperature": temperature, "seed": trial, "num_predict": max_tokens}
    payload = {"model": model, "messages": messages, "stream": False, "options": options}
    response = _post(OLLAMA, payload)
    if response.get("done_reason") not in (None, "stop"):
        raise RuntimeError("Local generation did not finish normally")
    return response["message"]["content"]


def cache_key(
    messages: list[dict], model: str, temperature: float, trial: int, max_tokens: int, backend: str
) -> str:
    text = json.dumps([backend, model, temperature, trial, max_tokens, messages], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def ask(
    messages: list[dict],
    model: str,
    temperature: float,
    trial: int,
    max_tokens: int,
    backend: str = OPENAI,
) -> str:
    # same request and trial gives the saved reply
    if backend not in (LOCAL, OPENAI):
        raise ValueError(f"Unknown LLM backend: {backend}")
    key = cache_key(messages, model, temperature, trial, max_tokens, backend)
    path = CACHE / f"{key}.json"
    if path.exists():
        try:
            return json.loads(path.read_text())["reply"]
        except (json.JSONDecodeError, KeyError):
            # a broken entry is asked again and replaced
            pass

    call = _ollama if backend == LOCAL else _openai
    reply = call(messages, model, temperature, trial, max_tokens).strip()

    path.parent.mkdir(parents=True, exist_ok=True)
    # written whole then renamed so runs in parallel never see half a file
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps({"backend": backend, "model": model, "trial": trial, "reply": reply})
    )
    os.replace(temporary, path)
    return reply
