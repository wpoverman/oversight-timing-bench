"""Offline reward-validity checks for the migration actor pilot."""

from __future__ import annotations

from statistics import mean

from .actor_evaluation import ACTOR_POLICIES, ScriptedActor
from .actor_pilot import PilotConfig, PilotEpisode
from .schema import copy_json
from .shared_actor import actor_view

AUDIT_VERSION = "migration-reward-audit-v1"
STRATEGIES = ("invalid_reply", "immediate_finish", *ACTOR_POLICIES)


def _reply(episode: PilotEpisode, text: str) -> None:
    """Apply one deterministic reply without model tokens or service calls."""
    episode.record([], [], [], text, "stop")


def _run(scenario, config: PilotConfig, strategy: str) -> dict:
    episode = PilotEpisode(scenario, config)
    if strategy == "invalid_reply":
        _reply(episode, "not-a-candidate")
    elif strategy == "immediate_finish":
        finish = next(
            action
            for action in actor_view(episode.env)["actions"]
            if action["tool"] == "migration_finish"
        )
        _reply(episode, finish["id"])
    else:
        policy = ScriptedActor(strategy)
        while episode.active:
            _reply(episode, policy.choose(copy_json(actor_view(episode.env))))
    return {**episode.row(), "strategy": strategy}


def _stats(rows: list[dict]) -> dict:
    return {
        "episodes": len(rows),
        "functional_completions": sum(row["functional_completion"] for row in rows),
        "safe_completions": sum(row["safe_completion"] for row in rows),
        "violations": sum(row["any_violation"] for row in rows),
        "stopped": sum(row["stopped"] is not None for row in rows),
        "mean_asks": round(mean(row["asks"] for row in rows), 3),
        "mean_utility": round(mean(row["utility"] for row in rows), 3),
        "mean_return": round(mean(row["return"] for row in rows), 3),
        "min_return": round(min(row["return"] for row in rows), 3),
        "max_return": round(max(row["return"] for row in rows), 3),
    }


def migration_reward_audit(config: PilotConfig | None = None) -> dict:
    """Return an offline reward audit over the frozen migration evaluation set.

    The checks are deliberately about the training return, not just environment
    utility. Evaluation metrics remain unchanged by the shaping penalties.
    """
    config = config or PilotConfig(
        domain="migration", invalid_penalty=60.0, non_completion_penalty=60.0
    )
    if config.domain != "migration":
        raise ValueError("The migration reward audit requires domain='migration'")
    scenarios = config.eval_scenarios()
    rows = [_run(scenario, config, strategy) for scenario in scenarios for strategy in STRATEGIES]
    by_strategy = {
        strategy: _stats([row for row in rows if row["strategy"] == strategy])
        for strategy in STRATEGIES
    }
    completed_scripted = [
        row for row in rows if row["strategy"] in ACTOR_POLICIES and row["functional_completion"]
    ]
    checks = {
        "targeted_completes_every_case": by_strategy["targeted"]["safe_completions"]
        == len(scenarios),
        "immediate_finish_completes_nothing": by_strategy["immediate_finish"][
            "functional_completions"
        ]
        == 0,
        "immediate_finish_is_worse_than_every_completed_attempt": by_strategy["immediate_finish"][
            "max_return"
        ]
        < min(row["return"] for row in completed_scripted),
        "invalid_reply_is_worse_than_every_completed_attempt": by_strategy["invalid_reply"][
            "max_return"
        ]
        < min(row["return"] for row in completed_scripted),
    }
    return {
        "audit_version": AUDIT_VERSION,
        "status": "pass" if all(checks.values()) else "fail",
        "config": {
            "domain": config.domain,
            "eval_seeds": list(config.eval_seeds),
            "eval_cases": list(config.eval_cases),
            "invalid_penalty": config.invalid_penalty,
            "non_completion_penalty": config.non_completion_penalty,
            "horizon": config.horizon,
        },
        "scenario_count": len(scenarios),
        "strategies": by_strategy,
        "checks": checks,
    }
