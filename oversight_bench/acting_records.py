"""Recorded tool-choice rollouts with exact offline replay.

These files contain evaluator-only state as well as the exact policy prompts.
Only agent_prompt and legal_names are passed to a policy. A journal is flushed
before each call, so invalid replies or interrupted calls leave a useful record.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from functools import cache
from pathlib import Path

from .acting_agent import agent_prompt, apply_agent_action, legal_names, parse_agent_action
from .environment import Environment
from .families import family_for
from .recording import episode_record, scenario_record
from .schema import canonical, digest
from .streaming import atomic_json

ACTING_RECORD_VERSION = "migration-tool-choice-v1"
FREE_ACTING_RECORD_VERSION = "migration-work-and-ask-v1"
PROGRESS_ACTING_RECORD_VERSION = "migration-work-and-ask-progress-v2"


def record_version(env):
    if env.instance.public_inputs.get("free_observation") == "compact-progress-v2":
        return PROGRESS_ACTING_RECORD_VERSION
    return (
        FREE_ACTING_RECORD_VERSION
        if getattr(family_for(env.instance), "agent_proposes", False)
        else ACTING_RECORD_VERSION
    )


@cache
def source_hashes():
    root = Path(__file__).parent
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }


def choices(env):
    return [asdict(tool) for tool in family_for(env.instance).agent_tools(env.snapshot())]


def recorded_rollout(
    instance, policy, directory, *, controller, horizon=48, budget=None, costs=None
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    env = Environment()
    env.reset(instance, horizon=horizon, budget=budget, cost_model=costs)
    initial = env.checkpoint()
    atomic_json(directory / "initial.json", initial)
    decisions = []
    previous = None
    status = "running"
    error_type = None
    try:
        with (directory / "decisions.jsonl").open("w") as journal:
            while env.observe().action_mask:
                prompt, legal = agent_prompt(env, previous), legal_names(env)
                row = {
                    "decision": len(decisions) + 1,
                    "prompt": prompt,
                    "legal_actions": legal,
                    "tool_candidates": choices(env),
                    "state_digest": digest(env.checkpoint()),
                    "previous_choice": previous,
                }
                # The attempted prompt survives even if model sampling fails.
                journal.write(canonical({"event": "request", **row}) + "\n")
                journal.flush()
                decisions.append(row)
                row["raw_reply"] = policy(prompt, legal)
                action = parse_agent_action(row["raw_reply"], legal)
                row["action"] = action
                step = apply_agent_action(env, action)
                row["reward"] = step.reward
                journal.write(canonical({"event": "result", **row}) + "\n")
                journal.flush()
                previous = action
        status = "completed"
    except BaseException as exc:
        # Do not put provider exception text or credentials into evidence.
        error_type = type(exc).__name__
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        raise
    finally:
        artifact = {
            "version": record_version(env),
            "source_hashes": source_hashes(),
            "controller": controller,
            "status": status,
            "error_type": error_type,
            "initial_checkpoint": initial,
            "decisions": decisions,
            "trace": env.trace,
            "final_checkpoint": env.checkpoint(),
            "metrics": env.metrics(),
        }
        atomic_json(directory / "rollout.json", artifact)
        atomic_json(directory / "scenario.json", scenario_record(env).model_dump(mode="json"))
    record = episode_record(env, controller, executor=record_version(env))
    atomic_json(directory / "episode.json", record.model_dump(mode="json"))
    return env.metrics()


def replay_acting(path):
    """Recompute tool arguments and rewards; never trust recorded tool payloads."""
    artifact = json.loads(Path(path).read_text())
    if (
        artifact["version"]
        not in (ACTING_RECORD_VERSION, FREE_ACTING_RECORD_VERSION, PROGRESS_ACTING_RECORD_VERSION)
        or artifact["status"] != "completed"
    ):
        raise ValueError("Expected a completed supported acting record")
    env = Environment.from_checkpoint(artifact["initial_checkpoint"])
    if artifact["version"] != record_version(env):
        raise ValueError("Acting record version does not match the environment")
    if len(artifact["decisions"]) != len(artifact["trace"]):
        raise ValueError("Decision/trace length mismatch")
    previous = None
    for index, (row, trace) in enumerate(zip(artifact["decisions"], artifact["trace"]), 1):
        if (
            row["decision"] != index
            or row["previous_choice"] != previous
            or row["state_digest"] != digest(env.checkpoint())
            or row["prompt"] != agent_prompt(env, previous)
            or row["legal_actions"] != legal_names(env)
            or row["tool_candidates"] != choices(env)
        ):
            raise ValueError("Acting policy input does not match replay")
        action = parse_agent_action(row["raw_reply"], row["legal_actions"])
        if action != row["action"]:
            raise ValueError("Recorded action differs from model reply")
        step = apply_agent_action(env, action)
        if step.trace != trace or step.reward != row["reward"]:
            raise ValueError("Acting transition does not match replay")
        previous = action
    if (
        env.observe().action_mask
        or canonical(env.checkpoint()) != canonical(artifact["final_checkpoint"])
        or canonical(env.metrics()) != canonical(artifact["metrics"])
    ):
        raise ValueError("Acting final state does not match replay")
    return env.metrics()
