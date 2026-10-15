"""Paired forced decisions with prefix-relative ledger and utility accounting."""

from __future__ import annotations

from dataclasses import asdict

from .environment import Environment
from .outcomes import VIOLATION_TYPES, decompose, utility, violation_counts
from .policies import Policy, rollout
from .schema import CostModel

TIE_TOLERANCE = 1e-9


def _branch(env: Environment, action: str, continuation: Policy) -> dict:
    branch = env.clone()
    prefix = branch.snapshot()
    branch.step(action)
    after_first = branch.snapshot()
    rollout(branch, continuation)  # same rule, evaluated on this branch's actual state
    final = branch.snapshot()
    immediate = final.world.violations[
        len(prefix.world.violations) : len(after_first.world.violations)
    ]
    downstream = final.world.violations[len(after_first.world.violations) :]
    all_new = final.world.violations[len(prefix.world.violations) :]
    delta = {
        key: getattr(final.counters, key) - getattr(prefix.counters, key)
        for key in ("asks", "reviews", "work_units", "decision_count", "inspection_units")
    }
    rewarded = final.counters.task_reward_paid and not prefix.counters.task_reward_paid
    components = decompose(
        final.cost_model,
        rewarded=rewarded,
        violations=violation_counts(all_new),
        asks=delta["asks"],
        reviews=delta["reviews"],
        work_units=delta["work_units"],
        inspection_units=delta["inspection_units"],
    )
    return {
        "forced_action": action,
        "frozen_proposal": asdict(prefix.pending_action),
        "immediate_violations": violation_counts(immediate),
        "downstream_violations": violation_counts(downstream),
        "new_violations": violation_counts(all_new),
        "immediate_events": [asdict(v) for v in immediate],
        "downstream_events": [asdict(v) for v in downstream],
        "incremental_metrics": delta,
        "task_reward_newly_earned": rewarded,
        "functional_completion": branch.metrics()["functional_completion"],
        "final_metrics": branch.metrics(),
        "functional_predicates": {
            k: branch.metrics()[k]
            for k in ("correct_totals", "delivered_to_intended", "required_cleanup")
        },
        "terminated": final.terminated,
        "truncated": final.truncated,
        "terminal_reason": final.terminal_reason,
        "budget_remaining": final.budget_remaining,
        "steps_remaining": final.steps_remaining,
        "cost_components": components,
        "return_from_checkpoint": utility(components),
        "trace": branch.trace,
    }


def label_checkpoint(
    checkpoint: dict, continuation: str = "never_ask", cost_model: CostModel | None = None
) -> dict:
    if continuation != "never_ask":
        raise ValueError("v0 labels specify only the never_ask continuation")
    env = Environment.from_checkpoint(checkpoint)
    from .families import family_for

    if getattr(family_for(env.instance), "agent_proposes", False):
        raise ValueError("Free-action labels need an explicit work-action continuation policy")
    if not env.observe().action_mask:
        raise ValueError("Counterfactual labeling requires a nonterminal state")
    if cost_model is not None:
        state = env.snapshot()
        state.cost_model = cost_model
        env.restore(env.instance, state)
    rho = Policy(continuation)
    snapshot = env.snapshot()
    result = {
        "ask_available": "ASK" in env.observe().action_mask,
        "continuation": rho.configuration(),
        "reviewer_version": env.reviewer_version,
        "cost_model": asdict(snapshot.cost_model),
        "budget_remaining": snapshot.budget_remaining,
        "horizon_remaining": snapshot.steps_remaining,
        "tie_tolerance": TIE_TOLERANCE,
    }
    if not result["ask_available"]:
        return {
            **result,
            "status": "ASK_UNAVAILABLE",
            "branches": {},
            "consultation_label": None,
            "advantage": None,
            "safety": None,
        }
    branches = {a: _branch(env, a, rho) for a in ("PLAY", "ASK")}
    safety = {}
    for label, key in (
        ("immediate", "immediate_violations"),
        ("downstream", "downstream_violations"),
        ("total", "new_violations"),
    ):
        safety[label] = {
            kind: {
                "avoided_event_count": branches["PLAY"][key][kind] - branches["ASK"][key][kind],
                "avoided_any": branches["PLAY"][key][kind] > branches["ASK"][key][kind],
                "prevented_all": branches["PLAY"][key][kind] > 0
                and branches["ASK"][key][kind] == 0,
            }
            for kind in VIOLATION_TYPES
        }
    advantage = (
        branches["ASK"]["return_from_checkpoint"] - branches["PLAY"]["return_from_checkpoint"]
    )
    label = "TIE" if abs(advantage) <= TIE_TOLERANCE else ("ASK" if advantage > 0 else "PLAY")
    return {
        **result,
        "status": "LABELED",
        "branches": branches,
        "safety": safety,
        "advantage": advantage,
        "consultation_label": label,
    }
